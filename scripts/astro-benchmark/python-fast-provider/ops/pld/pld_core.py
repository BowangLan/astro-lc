"""Pure Python implementation of Lightkurve-compatible PLD (Pixel Level Decorrelation) corrector.

Matches apps/web/src/lib/correctors/pldcorrector/pldcorrector.ts and Lightkurve's
PLDCorrector, with a clean top-level core function suitable for fast-anything PyO3 Rust porting.

Adapted from Lightkurve, Copyright (c) 2018-2021 The Authors, MIT (see LICENSE).
https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/pldcorrector.py
https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
"""

from __future__ import annotations

import math
import struct
from typing import Any, Callable

_PACK_F32 = struct.Struct("<f").pack
_UNPACK_F32 = struct.Struct("<f").unpack
_MIN_NORMAL_F64 = 2.2250738585072014e-308
_EPS_F64 = 2.220446049250313e-16
_NORMAL_MIN = 2.0**-400
_NORMAL_MAX = 2.0**400
_TINY_ROT = 2.0**-484
_HUGE_ROT = 2.0**484


def _fround(v: float) -> float:
    if math.isnan(v) or math.isinf(v):
        return v
    try:
        return _UNPACK_F32(_PACK_F32(v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def _supported_value(v: float) -> bool:
    if not math.isfinite(v):
        return False
    if v == 0.0:
        return True
    av = abs(v)
    return _NORMAL_MIN <= av <= _NORMAL_MAX


def _median(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    n = len(finite)
    if n == 0:
        return math.nan
    finite.sort()
    mid = n // 2
    if n & 1:
        return finite[mid]
    return (finite[mid - 1] + finite[mid]) * 0.5


def _pairwise_sum_f64(values: list[float], start: int, length: int) -> float:
    if length < 8:
        s = -0.0
        for i in range(start, start + length):
            s += values[i]
        return s
    if length > 128:
        half = (length // 2 // 8) * 8
        return _pairwise_sum_f64(values, start, half) + _pairwise_sum_f64(
            values, start + half, length - half
        )
    s0 = values[start]
    s1 = values[start + 1]
    s2 = values[start + 2]
    s3 = values[start + 3]
    s4 = values[start + 4]
    s5 = values[start + 5]
    s6 = values[start + 6]
    s7 = values[start + 7]
    end = start + length - (length % 8)
    for i in range(start + 8, end, 8):
        s0 += values[i]
        s1 += values[i + 1]
        s2 += values[i + 2]
        s3 += values[i + 3]
        s4 += values[i + 4]
        s5 += values[i + 5]
        s6 += values[i + 6]
        s7 += values[i + 7]
    total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
    for i in range(end, start + length):
        total += values[i]
    return total


def _pairwise_sum_f32(values: list[float], start: int, length: int) -> float:
    if length < 8:
        s = -0.0
        for i in range(start, start + length):
            s = _fround(s + values[i])
        return s
    if length > 128:
        half = (length // 2 // 8) * 8
        return _fround(
            _pairwise_sum_f32(values, start, half)
            + _pairwise_sum_f32(values, start + half, length - half)
        )
    sums = values[start : start + 8]
    end = start + length - (length % 8)
    for i in range(start + 8, end, 8):
        for lane in range(8):
            sums[lane] = _fround(sums[lane] + values[i + lane])
    total = _fround(
        _fround(_fround(sums[0] + sums[1]) + _fround(sums[2] + sums[3]))
        + _fround(_fround(sums[4] + sums[5]) + _fround(sums[6] + sums[7]))
    )
    for i in range(end, start + length):
        total = _fround(total + values[i])
    return total


def _population_std(values: list[float]) -> float:
    sample = [v for v in values if math.isfinite(v)]
    n = len(sample)
    if n == 0:
        return math.nan
    center = _pairwise_sum_f64(sample, 0, n) / n
    squares = [(v - center) * (v - center) for v in sample]
    return math.sqrt(_pairwise_sum_f64(squares, 0, n) / n)


def _float32_population_std(values: list[float]) -> float:
    sample = [_fround(v) for v in values]
    n = len(sample)
    if n == 0:
        return math.nan
    center = _fround(_pairwise_sum_f32(sample, 0, n) / n)
    squares = []
    for v in sample:
        d = _fround(v - center)
        squares.append(_fround(d * d))
    return _fround(math.sqrt(_fround(_pairwise_sum_f32(squares, 0, n) / n)))


def _threshold_pld_pixels(
    image: list[float],
    width: int,
    height: int,
    threshold: float = 3.0,
    closest_to_center: bool = True,
) -> list[int]:
    center = _median(image)
    mad = _median([abs(v - center) for v in image])
    cutoff = center + 1.4826 * mad * threshold
    selected = [(0.0 if math.isnan(v) else v) >= cutoff for v in image]
    if not closest_to_center:
        return [i for i, on in enumerate(selected) if on]
    closest = -1
    best_dist = math.inf
    hw = width / 2.0
    hh = height / 2.0
    for idx, on in enumerate(selected):
        if on:
            d = math.hypot((idx % width) - hw, (idx // width) - hh)
            if d < best_dist:
                best_dist = d
                closest = idx
    if closest == -1:
        return []
    visited = {closest}
    queue = [closest]
    cursor = 0
    while cursor < len(queue):
        i = queue[cursor]
        cursor += 1
        col = i % width
        row = i // width
        if col > 0:
            nxt = i - 1
            if selected[nxt] and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
        if col + 1 < width:
            nxt = i + 1
            if selected[nxt] and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
        if row > 0:
            nxt = i - width
            if selected[nxt] and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
        if row + 1 < height:
            nxt = i + width
            if selected[nxt] and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return sorted(visited)


def _median_image(
    pixel_values: list[float],
    values_is_f32: bool,
    frame_size: int,
    cadence_rows: list[int],
) -> list[float]:
    image = [0.0] * frame_size
    for pixel in range(frame_size):
        col = [pixel_values[row * frame_size + pixel] for row in cadence_rows]
        m = _median(col)
        image[pixel] = _fround(m) if values_is_f32 else m
    return image


def _read_regressors(
    pixel_values: list[float],
    values_is_f32: bool,
    frame_size: int,
    rows: list[int],
    pixels: list[int],
    divisor: list[float] | None,
) -> list[list[float]]:
    n_rows = len(rows)
    n_pix = len(pixels)
    if n_rows == 0 or n_pix == 0:
        return []
    cols: list[list[float]] = [[] for _ in range(n_pix)]
    finite_flags: list[bool] = [False] * n_pix
    for i, row in enumerate(rows):
        base = row * frame_size
        div = divisor[i] if divisor is not None else 1.0
        for p_idx, pixel in enumerate(pixels):
            val = pixel_values[base + pixel] / div
            if values_is_f32:
                val = _fround(val)
            is_fin = math.isfinite(val)
            if i == 0:
                finite_flags[p_idx] = is_fin
            elif is_fin != finite_flags[p_idx]:
                raise ValueError(
                    "PLD requires the same regressor pixels to be finite at every retained cadence."
                )
            cols[p_idx].append(val)
    return [cols[p_idx] for p_idx in range(n_pix) if finite_flags[p_idx]]


def _products(columns: list[list[float]], order: int, rows: int) -> list[list[float]]:
    result: list[list[float]] = []

    def visit(start_col: int, remaining: int, current: list[float]) -> None:
        if remaining == 0:
            result.append(current)
            return
        for i in range(start_col, len(columns)):
            if len(result) >= 2048:
                raise ValueError("PLD polynomial expansion exceeds the browser's 2,048-column limit.")
            col = columns[i]
            nxt = [current[r] * col[r] for r in range(rows)]
            visit(i, remaining - 1, nxt)

    visit(0, order, [1.0] * rows)
    return result


def _preflight_design(
    rows: int,
    knots: int,
    order: int,
    components: int,
    pld_pixels: int,
    background_pixels: int,
) -> None:
    max_columns = 2048
    max_elements = 8_000_000

    def check(cols: int) -> None:
        if cols > max_columns:
            raise ValueError("PLD fit exceeds the browser's 2,048-column limit.")
        if rows * cols > max_elements:
            raise ValueError("This PLD design matrix exceeds the browser's 8-million-value limit.")

    check(knots + 1)
    if rows * max(pld_pixels, background_pixels) > max_elements:
        raise ValueError("This PLD design matrix exceeds the browser's 8-million-value limit.")
    base = min(components, pld_pixels)
    model_cols = knots + 1 + min(components, background_pixels)
    check(model_cols)
    if base == 0:
        return
    check(model_cols + order)
    expansion = 1
    for power in range(1, order + 1):
        expansion = (expansion * (base + power - 1)) // power
        check(expansion)
        model_cols += min(components, expansion)
        check(model_cols)


class _Mt19937:
    """NumPy RandomState's MT19937 double uniforms."""

    def __init__(self, seed: int) -> None:
        state = [0] * 624
        state[0] = seed & 0xFFFFFFFF
        for i in range(1, 624):
            prev = state[i - 1]
            state[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF
        self.state = state
        self.index = 624

    def _next_u32(self) -> int:
        if self.index >= 624:
            st = self.state
            for i in range(624):
                bits = (st[i] & 0x80000000) | (st[(i + 1) % 624] & 0x7FFFFFFF)
                st[i] = st[(i + 397) % 624] ^ (bits >> 1) ^ (0x9908B0DF if (bits & 1) else 0)
            self.index = 0
        w = self.state[self.index]
        self.index += 1
        w ^= w >> 11
        w ^= (w << 7) & 0x9D2C5680
        w ^= (w << 15) & 0xEFC60000
        w ^= w >> 18
        return w & 0xFFFFFFFF

    def uniform(self) -> float:
        a = self._next_u32() >> 5
        b = self._next_u32() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0


def _matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    m = len(left)
    k = len(right)
    n = len(right[0]) if k > 0 else 0
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        li = left[i]
        oi = out[i]
        for p in range(k):
            lv = li[p]
            rp = right[p]
            for j in range(n):
                oi[j] += lv * rp[j]
    return out


def _transpose(mat: list[list[float]]) -> list[list[float]]:
    if not mat:
        return []
    m = len(mat)
    n = len(mat[0])
    return [[mat[r][c] for r in range(m)] for c in range(n)]


def _permuted_lower(mat: list[list[float]]) -> list[list[float]]:
    rows = len(mat)
    cols = len(mat[0])
    packed = [row[:] for row in mat]
    perm = list(range(rows))
    for col in range(cols):
        pivot = col
        best = abs(packed[col][col])
        for row in range(col + 1, rows):
            v = abs(packed[row][col])
            if v > best:
                best = v
                pivot = row
        if pivot != col:
            packed[col], packed[pivot] = packed[pivot], packed[col]
            perm[col], perm[pivot] = perm[pivot], perm[col]
        diag = packed[col][col]
        if diag != 0.0:
            if abs(diag) >= _MIN_NORMAL_F64:
                recip = 1.0 / diag
                for row in range(col + 1, rows):
                    packed[row][col] *= recip
            else:
                for row in range(col + 1, rows):
                    packed[row][col] /= diag
        p_col = packed[col]
        for row in range(col + 1, rows):
            p_row = packed[row]
            factor = -p_row[col]
            for trailing in range(col + 1, cols):
                p_row[trailing] += factor * p_col[trailing]
    result = [[0.0] * cols for _ in range(rows)]
    for row in range(rows):
        dst = result[perm[row]]
        src = packed[row]
        for col in range(cols):
            if row > col:
                dst[col] = src[col]
            elif row == col:
                dst[col] = 1.0
            else:
                dst[col] = 0.0
    return result


def _reflector_norm(values: list[float]) -> float:
    s0 = s1 = s2 = s3 = 0.0
    n = len(values)
    end = n - (n % 4)
    for i in range(0, end, 4):
        v0 = values[i]
        v1 = values[i + 1]
        v2 = values[i + 2]
        v3 = values[i + 3]
        s0 += v0 * v0
        s1 += v1 * v1
        s2 += v2 * v2
        s3 += v3 * v3
    rem = n - end
    if rem == 3:
        s0 += values[end] * values[end]
        s1 += values[end + 1] * values[end + 1]
        s3 += values[end + 2] * values[end + 2]
    elif rem == 2:
        s2 += values[end] * values[end]
        s3 += values[end + 1] * values[end + 1]
    elif rem == 1:
        s3 += values[end] * values[end]
    return math.sqrt((s0 + s2) + (s1 + s3))


def _strided_reflector_norm(values: list[float]) -> float:
    low = 0.0
    high = 0.0
    for i, v in enumerate(values):
        if i & 1:
            high += v * v
        else:
            low += v * v
    return math.sqrt(low + high)


def _generate_reflector(alpha: float, tail: list[float], contiguous: bool) -> tuple[float, float, list[float]]:
    values = tail[:]
    norm = _reflector_norm(values) if contiguous else _strided_reflector_norm(values)
    beta = alpha
    tau = 0.0
    if norm != 0.0:
        aa = abs(alpha)
        large = aa if aa >= norm else norm
        small = norm if aa >= norm else aa
        r = small / large
        mag = large * math.sqrt(1.0 + r * r)
        beta = mag if alpha < 0.0 else -mag
        tau = (beta - alpha) / beta
        inv = 1.0 / (alpha - beta)
        for i in range(len(values)):
            values[i] *= inv
    return beta, tau, values


def _apply_reflector(mat: list[list[float]], vec: list[float], tau: float, side: str) -> list[list[float]]:
    out = [row[:] for row in mat]
    if tau == 0.0 or not out or not out[0]:
        return out
    last_v = len(vec)
    while last_v > 0 and vec[last_v - 1] == 0.0:
        last_v -= 1
    if side == "L":
        last_c = len(out[0])
        while last_c > 0 and all(out[r][last_c - 1] == 0.0 for r in range(last_v)):
            last_c -= 1
    else:
        last_c = len(out)
        while last_c > 0 and all(out[last_c - 1][c] == 0.0 for c in range(last_v)):
            last_c -= 1
    if last_v == 0 or last_c == 0:
        return out
    if side == "L":
        work = [0.0] * last_c
        for r in range(last_v):
            vr = vec[r]
            row_r = out[r]
            for c in range(last_c):
                work[c] += row_r[c] * vr
        for r in range(last_v):
            scaled = -tau * vec[r]
            row_r = out[r]
            for c in range(last_c):
                row_r[c] += scaled * work[c]
    else:
        work = [0.0] * last_c
        for r in range(last_c):
            row_r = out[r]
            s = 0.0
            for c in range(last_v):
                s += row_r[c] * vec[c]
            work[r] = s
        for r in range(last_c):
            scaled = -tau * work[r]
            row_r = out[r]
            for c in range(last_v):
                row_r[c] += scaled * vec[c]
    return out


def _pca_qr_factorization(
    mat: list[list[float]], require_domain: bool = True
) -> tuple[list[list[float]], list[float], list[list[float]]] | None:
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    if rows < cols or cols == 0:
        return None
    if require_domain:
        if rows - cols < 64:
            return None
        for row in mat:
            for v in row:
                if not _supported_value(v):
                    return None
    a = [row[:] for row in mat]
    tau = [0.0] * cols
    for col in range(cols):
        tail = [a[r][col] for r in range(col + 1, rows)]
        alpha = a[col][col]
        if require_domain and (not _supported_value(alpha) or any(not _supported_value(v) for v in tail)):
            return None
        beta, t, scaled_tail = _generate_reflector(alpha, tail, True)
        tau[col] = t
        for idx, v in enumerate(scaled_tail):
            a[col + 1 + idx][col] = v
        a[col][col] = 1.0
        if t != 0.0 and col + 1 < cols:
            vec = [a[r][col] for r in range(col, rows)]
            width = cols - col - 1
            work = [0.0] * width
            for r in range(col, rows):
                vr = vec[r - col]
                row_r = a[r]
                for c in range(width):
                    work[c] += row_r[col + 1 + c] * vr
            for r in range(col, rows):
                scaled = a[r][col] * (-t)
                row_r = a[r]
                for c in range(width):
                    row_r[col + 1 + c] += scaled * work[c]
        a[col][col] = beta
    packed = [row[:] for row in a]
    for col in range(cols - 1, -1, -1):
        a[col][col] = 1.0
        t = tau[col]
        if t != 0.0 and col + 1 < cols:
            vec = [a[r][col] for r in range(col, rows)]
            width = cols - col - 1
            work = [0.0] * width
            for r in range(col, rows):
                vr = vec[r - col]
                row_r = a[r]
                for c in range(width):
                    work[c] += row_r[col + 1 + c] * vr
            for r in range(col, rows):
                scaled = a[r][col] * (-t)
                row_r = a[r]
                for c in range(width):
                    row_r[col + 1 + c] += scaled * work[c]
        for r in range(col + 1, rows):
            a[r][col] *= -t
        a[col][col] = 1.0 - t
        for r in range(col):
            a[r][col] = 0.0
    return packed, tau, a


def _pca_orthogonal_matrix(mat: list[list[float]]) -> list[list[float]]:
    res = _pca_qr_factorization(mat, require_domain=True)
    if res is not None:
        return res[2]
    res2 = _pca_qr_factorization(mat, require_domain=False)
    if res2 is None:
        raise ValueError("Unable to compute QR orthogonal matrix.")
    return res2[2]


def _pca_lq_factorization(
    mat: list[list[float]],
) -> tuple[list[list[float]], list[float], list[list[float]]] | None:
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    if rows < 2 or rows > 25 or cols < rows or cols > 512:
        return None
    for row in mat:
        for v in row:
            if not _supported_value(v):
                return None
    a = [row[:] for row in mat]
    tau: list[float] = []
    for i in range(rows):
        for v in a[i][i:]:
            if not _supported_value(v):
                return None
        beta, t, tail = _generate_reflector(a[i][i], a[i][i + 1 :], False)
        tau.append(t)
        a[i][i] = beta
        for j, v in enumerate(tail):
            a[i][i + 1 + j] = v
        if i + 1 < rows:
            sub = [a[r][i:] for r in range(i + 1, rows)]
            updated = _apply_reflector(sub, [1.0] + tail, t, "R")
            for j, urow in enumerate(updated):
                a[i + 1 + j][i:] = urow
    packed = [row[:] for row in a]
    for i in range(rows - 1, -1, -1):
        if i < cols - 1:
            if i < rows - 1:
                a[i][i] = 1.0
                sub = [a[r][i:] for r in range(i + 1, rows)]
                updated = _apply_reflector(sub, a[i][i:], tau[i], "R")
                for j, urow in enumerate(updated):
                    a[i + 1 + j][i:] = urow
            for j in range(i + 1, cols):
                a[i][j] *= -tau[i]
        a[i][i] = 1.0 - tau[i]
        for j in range(i):
            a[i][j] = 0.0
    return packed, tau, a


def _pca_bidiagonal_factor(
    mat: list[list[float]], require_domain: bool = True
) -> tuple[list[list[float]], list[float], list[float], list[float], list[float]] | None:
    m = len(mat)
    n = len(mat[0]) if m > 0 else 0
    if m < 1 or n < 1:
        return None
    size = min(m, n)
    if require_domain:
        if m > 512 or n > 512 or size > 25:
            return None
        for row in mat:
            for v in row:
                if not _supported_value(v):
                    return None
    a = [row[:] for row in mat]
    diag = [0.0] * size
    offdiag = [0.0] * max(0, size - 1)
    tauq = [0.0] * size
    taup = [0.0] * size

    def make_ref(row: int, col: int, vertical: bool) -> float | None:
        tail = [a[r][col] for r in range(row + 1, m)] if vertical else a[row][col + 1 :]
        if require_domain and (not _supported_value(a[row][col]) or any(not _supported_value(v) for v in tail)):
            return None
        beta, t, scaled = _generate_reflector(a[row][col], tail, vertical or m == 1)
        a[row][col] = beta
        if vertical:
            for k, v in enumerate(scaled):
                a[row + 1 + k][col] = v
        else:
            for k, v in enumerate(scaled):
                a[row][col + 1 + k] = v
        return t

    def apply_ref(row: int, col: int, vrow: int, vcol: int, vertical: bool, t: float) -> None:
        vec = [a[r][vcol] for r in range(vrow, m)] if vertical else a[vrow][vcol:]
        sub = [a[r][col:] for r in range(row, m)]
        updated = _apply_reflector(sub, vec, t, "L" if vertical else "R")
        for i, urow in enumerate(updated):
            a[row + i][col:] = urow

    if m >= n:
        for i in range(size):
            q = make_ref(i, i, True)
            if q is None:
                return None
            tauq[i] = q
            diag[i] = a[i][i]
            a[i][i] = 1.0
            if i < n - 1:
                apply_ref(i, i + 1, i, i, True, q)
            a[i][i] = diag[i]
            if i < n - 1:
                p = make_ref(i, i + 1, False)
                if p is None:
                    return None
                taup[i] = p
                offdiag[i] = a[i][i + 1]
                a[i][i + 1] = 1.0
                apply_ref(i + 1, i + 1, i, i + 1, False, p)
                a[i][i + 1] = offdiag[i]
    else:
        for i in range(size):
            p = make_ref(i, i, False)
            if p is None:
                return None
            taup[i] = p
            diag[i] = a[i][i]
            a[i][i] = 1.0
            if i < m - 1:
                apply_ref(i + 1, i, i, i, False, p)
            a[i][i] = diag[i]
            if i < m - 1:
                q = make_ref(i + 1, i, True)
                if q is None:
                    return None
                tauq[i] = q
                offdiag[i] = a[i + 1][i]
                a[i + 1][i] = 1.0
                apply_ref(i + 1, i + 1, i + 1, i, True, q)
                a[i + 1][i] = offdiag[i]
    return a, diag, offdiag, tauq, taup


def _copysign(mag: float, sign: float) -> float:
    return math.copysign(abs(mag), sign)


def _pca_triangular_svd(f: float, g: float, h: float) -> tuple[float, float, float, float, float, float]:
    ft = f
    fa = abs(f)
    ht = h
    ha = abs(h)
    maximum = 1
    swap = ha > fa
    if swap:
        maximum = 3
        ft, ht = ht, ft
        fa, ha = ha, fa
    gt = g
    ga = abs(g)
    min_s = max_s = lc = rc = ls = rs = 0.0
    if ga == 0.0:
        min_s = ha
        max_s = fa
        lc = rc = 1.0
    else:
        normal = True
        if ga > fa:
            maximum = 2
            if fa / ga < _EPS_F64 * 0.5:
                normal = False
                max_s = ga
                min_s = fa / (ga / ha) if ha > 1.0 else (fa / ga) * ha
                lc = 1.0
                ls = ht / gt
                rs = 1.0
                rc = ft / gt
        if normal:
            diff = fa - ha
            rel_diff = 1.0 if diff == fa else diff / fa
            ratio = gt / ft
            rot = 2.0 - rel_diff
            sq = ratio * ratio
            sum_norm = math.sqrt(rot * rot + sq)
            diff_norm = abs(ratio) if rel_diff == 0.0 else math.sqrt(rel_diff * rel_diff + sq)
            avg = 0.5 * (sum_norm + diff_norm)
            min_s = ha / avg
            max_s = fa * avg
            if sq == 0.0:
                if rel_diff == 0.0:
                    rot = _copysign(2.0, ft) * _copysign(1.0, gt)
                else:
                    rot = gt / _copysign(diff, ft) + ratio / rot
            else:
                rot = (ratio / (sum_norm + rot) + ratio / (diff_norm + rel_diff)) * (1.0 + avg)
            rel_diff = math.sqrt(rot * rot + 4.0)
            rc = 2.0 / rel_diff
            rs = rot / rel_diff
            lc = (rs * ratio + rc) / avg
            ls = ((ht / ft) * rs) / avg
    if swap:
        csl, snl, csr, snr = rs, rc, ls, lc
    else:
        csl, snl, csr, snr = lc, ls, rc, rs
    if maximum == 1:
        sgn = _copysign(1.0, csr) * _copysign(1.0, csl) * _copysign(1.0, f)
    elif maximum == 2:
        sgn = _copysign(1.0, snr) * _copysign(1.0, csl) * _copysign(1.0, g)
    else:
        sgn = _copysign(1.0, snr) * _copysign(1.0, snl) * _copysign(1.0, h)
    max_s = _copysign(max_s, sgn)
    min_s = _copysign(min_s, sgn * _copysign(1.0, f) * _copysign(1.0, h))
    return min_s, max_s, csl, snl, csr, snr


def _pca_bidiagonal_rotation(f: float, g: float) -> tuple[float, float, float]:
    if g == 0.0:
        return 1.0, 0.0, f
    if f == 0.0:
        return 0.0, 1.0, g
    fs = f
    gs = g
    scale = max(abs(fs), abs(gs))
    count = 0
    if scale >= _HUGE_ROT:
        while scale >= _HUGE_ROT:
            count += 1
            fs *= _TINY_ROT
            gs *= _TINY_ROT
            scale = max(abs(fs), abs(gs))
    elif scale <= _TINY_ROT:
        while scale <= _TINY_ROT:
            count -= 1
            fs *= _HUGE_ROT
            gs *= _HUGE_ROT
            scale = max(abs(fs), abs(gs))
    r = math.sqrt(fs * fs + gs * gs)
    c = fs / r
    s = gs / r
    while count > 0:
        r *= _HUGE_ROT
        count -= 1
    while count < 0:
        r *= _TINY_ROT
        count += 1
    if abs(f) > abs(g) and c < 0.0:
        c = -c
        s = -s
        r = -r
    return c, s, r


def _pca_triangular_singular_values(f: float, g: float, h: float) -> tuple[float, float]:
    fa = abs(f)
    ga = abs(g)
    ha = abs(h)
    mn = fa if fa < ha else ha
    mx = ha if fa < ha else fa
    if mn == 0.0:
        if mx == 0.0:
            return 0.0, ga
        hi = mx if mx >= ga else ga
        ratio = (ga if mx >= ga else mx) / hi
        return 0.0, hi * math.sqrt(ratio * ratio + 1.0)
    if ga < mx:
        a_s = 1.0 + mn / mx
        a_t = (mx - mn) / mx
        a_u = (ga / mx) ** 2
        c = 2.0 / (math.sqrt(a_s * a_s + a_u) + math.sqrt(a_t * a_t + a_u))
        return mn * c, mx / c
    a_u = mx / ga
    if a_u == 0.0:
        return (mn * mx) / ga, ga
    a_s = (1.0 + mn / mx) * a_u
    a_t = ((mx - mn) / mx) * a_u
    c = 1.0 / (math.sqrt(a_s * a_s + 1.0) + math.sqrt(a_t * a_t + 1.0))
    small = mn * c * a_u
    return small + small, ga / (c + c)


def _pca_bidiagonal_qr_svd(
    diagonal: list[float],
    off_diagonal: list[float],
    uplo: str = "U",
) -> tuple[list[float], list[list[float]], list[list[float]], int]:
    d = diagonal[:]
    e = off_diagonal[:]
    n = len(d)
    u = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    vt = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    eps = _EPS_F64 * 0.5
    tol = max(10.0, min(100.0, eps**-0.125)) * eps

    def apply_rot(
        mat: list[list[float]],
        start: int,
        cosines: list[float],
        sines: list[float],
        side: str,
        forward: bool,
    ) -> None:
        indices = range(len(cosines)) if forward else range(len(cosines) - 1, -1, -1)
        for idx in indices:
            c = cosines[idx]
            s = sines[idx]
            if c == 1.0 and s == 0.0:
                continue
            a_i = start + idx
            b_i = a_i + 1
            if side == "L":
                row_a = mat[a_i]
                row_b = mat[b_i]
                for j in range(n):
                    first = row_a[j]
                    second = row_b[j]
                    row_a[j] = c * first + s * second
                    row_b[j] = c * second - s * first
            else:
                for j in range(n):
                    row_j = mat[j]
                    first = row_j[a_i]
                    second = row_j[b_i]
                    row_j[a_i] = c * first + s * second
                    row_j[b_i] = c * second - s * first

    if uplo == "L":
        cosines = []
        sines = []
        for i in range(n - 1):
            c, s, r = _pca_bidiagonal_rotation(d[i], e[i])
            d[i] = r
            e[i] = s * d[i + 1]
            d[i + 1] *= c
            cosines.append(c)
            sines.append(s)
        apply_rot(u, 0, cosines, sines, "R", True)

    smallest = abs(d[0])
    mu = smallest
    if smallest != 0.0:
        for i in range(1, n):
            mu = abs(d[i]) * (mu / (mu + abs(e[i - 1])))
            if mu < smallest:
                smallest = mu
            if smallest == 0.0:
                break
    threshold = max(tol * (smallest / math.sqrt(n)), 6.0 * (n * (n * _MIN_NORMAL_F64)))
    m = n - 1
    old_start = -2
    old_end = -2
    direction = 0
    iter_rem = -1
    iter_groups = 0
    while m > 0:
        if iter_rem >= n:
            iter_rem -= n
            iter_groups += 1
            if iter_groups >= 6 * n:
                info = sum(1 for v in e if v != 0.0)
                return d, u, vt, info
        maximum = abs(d[m])
        split = -1
        for i in range(m - 1, -1, -1):
            if abs(e[i]) <= threshold:
                split = i
                e[i] = 0.0
                break
            ad = abs(d[i])
            ae = abs(e[i])
            if ad > maximum:
                maximum = ad
            if ae > maximum:
                maximum = ae
        if split == m - 1:
            m -= 1
            continue
        start = split + 1
        if start == m - 1:
            min_s, max_s, csl, snl, csr, snr = _pca_triangular_svd(d[m - 1], e[m - 1], d[m])
            d[m - 1] = max_s
            e[m - 1] = 0.0
            d[m] = min_s
            apply_rot(vt, m - 1, [csr], [snr], "L", True)
            apply_rot(u, m - 1, [csl], [snl], "R", True)
            m -= 2
            continue
        if start > old_end or m < old_start:
            direction = 1 if abs(d[start]) >= abs(d[m]) else 2
        minimum = 0.0
        converged_split = False
        if direction == 1:
            if abs(e[m - 1]) <= tol * abs(d[m]):
                e[m - 1] = 0.0
                continue
            mu = abs(d[start])
            minimum = mu
            for i in range(start, m):
                if abs(e[i]) <= tol * mu:
                    e[i] = 0.0
                    converged_split = True
                    break
                mu = abs(d[i + 1]) * (mu / (mu + abs(e[i])))
                if mu < minimum:
                    minimum = mu
        else:
            if abs(e[start]) <= tol * abs(d[start]):
                e[start] = 0.0
                continue
            mu = abs(d[m])
            minimum = mu
            for i in range(m - 1, start - 1, -1):
                if abs(e[i]) <= tol * mu:
                    e[i] = 0.0
                    converged_split = True
                    break
                mu = abs(d[i]) * (mu / (mu + abs(e[i])))
                if mu < minimum:
                    minimum = mu
        if converged_split:
            continue
        old_start = start
        old_end = m
        shift = 0.0
        if n * tol * (minimum / maximum) > max(eps, 0.01 * tol):
            sll = abs(d[start] if direction == 1 else d[m])
            if direction == 1:
                shift = _pca_triangular_singular_values(d[m - 1], e[m - 1], d[m])[0]
            else:
                shift = _pca_triangular_singular_values(d[start], e[start], d[start + 1])[0]
            if sll > 0.0 and (shift / sll) ** 2 < eps:
                shift = 0.0
        iter_rem += m - start
        span = m - start
        cr = [0.0] * span
        sr = [0.0] * span
        cl = [0.0] * span
        sl = [0.0] * span
        if shift == 0.0:
            cs = 1.0
            oldcs = 1.0
            oldsn = 0.0
            begin = start if direction == 1 else m
            end = m if direction == 1 else start
            step = 1 if direction == 1 else -1
            i = begin
            while i != end:
                off = i if direction == 1 else i - 1
                nxt = i + step
                c, s, r = _pca_bidiagonal_rotation(d[i] * cs, e[off])
                cs = c
                if i != begin:
                    e[i - 1 if direction == 1 else i] = oldsn * r
                oldcs, oldsn, rr = _pca_bidiagonal_rotation(oldcs * r, d[nxt] * s)
                d[i] = rr
                j = i - start if direction == 1 else i - start - 1
                cr[j] = cs
                sr[j] = s if direction == 1 else -s
                cl[j] = oldcs
                sl[j] = oldsn if direction == 1 else -oldsn
                i += step
            finish = m if direction == 1 else start
            h_val = d[finish] * cs
            d[finish] = h_val * oldcs
            e[m - 1 if direction == 1 else start] = h_val * oldsn
        else:
            begin = start if direction == 1 else m
            end = m if direction == 1 else start
            step = 1 if direction == 1 else -1
            f_val = (abs(d[begin]) - shift) * (_copysign(1.0, d[begin]) + shift / d[begin])
            g_val = e[start if direction == 1 else m - 1]
            i = begin
            while i != end:
                off = i if direction == 1 else i - 1
                nxt = i + step
                cosr, sinr, r = _pca_bidiagonal_rotation(f_val, g_val)
                if i != begin:
                    e[i - 1 if direction == 1 else i] = r
                f_val = cosr * d[i] + sinr * e[off]
                e[off] = cosr * e[off] - sinr * d[i]
                g_val = sinr * d[nxt]
                d[nxt] *= cosr
                cosl, sinl, rr = _pca_bidiagonal_rotation(f_val, g_val)
                d[i] = rr
                f_val = cosl * e[off] + sinl * d[nxt]
                d[nxt] = cosl * d[nxt] - sinl * e[off]
                if nxt != end:
                    oi = i + 1 if direction == 1 else i - 2
                    g_val = sinl * e[oi]
                    e[oi] *= cosl
                j = i - start if direction == 1 else i - start - 1
                cr[j] = cosr
                sr[j] = sinr if direction == 1 else -sinr
                cl[j] = cosl
                sl[j] = sinl if direction == 1 else -sinl
                i += step
            e[m - 1 if direction == 1 else start] = f_val
        forward = direction == 1
        apply_rot(vt, start, cr if forward else cl, sr if forward else sl, "L", forward)
        apply_rot(u, start, cl if forward else cr, sl if forward else sr, "R", forward)
        check_idx = m - 1 if forward else start
        if abs(e[check_idx]) <= threshold:
            e[check_idx] = 0.0

    for i in range(n):
        if d[i] == 0.0:
            d[i] = 0.0
        if d[i] < 0.0:
            d[i] = -d[i]
            row_i = vt[i]
            for j in range(n):
                row_i[j] = -row_i[j]
    for i in range(n - 1):
        idx = 0
        min_v = d[0]
        for j in range(1, n - i):
            if d[j] <= min_v:
                idx = j
                min_v = d[j]
        last = n - 1 - i
        if idx != last:
            d[idx] = d[last]
            d[last] = min_v
            vt[idx], vt[last] = vt[last], vt[idx]
            for j in range(n):
                u[j][idx], u[j][last] = u[j][last], u[j][idx]
    return d, u, vt, 0


def _small_divide_conquer(
    diagonal: list[float],
    off_diagonal: list[float],
    uplo: str = "U",
) -> tuple[list[float], list[list[float]], list[list[float]], int]:
    d = diagonal[:]
    e = off_diagonal[:]
    n = len(d)
    if n == 1:
        return [abs(d[0])], [[-1.0 if d[0] < 0.0 else 1.0]], [[1.0]], 0
    cosines: list[float] = []
    sines: list[float] = []
    if uplo == "L":
        for i in range(n - 1):
            c, s, r = _pca_bidiagonal_rotation(d[i], e[i])
            d[i] = r
            e[i] = s * d[i + 1]
            d[i + 1] *= c
            cosines.append(c)
            sines.append(-s)
    diag, left, right_t, info = _pca_bidiagonal_qr_svd(d, e, "U")

    def swap(i: int, j: int) -> None:
        diag[i], diag[j] = diag[j], diag[i]
        right_t[i], right_t[j] = right_t[j], right_t[i]
        for row in range(n):
            left[row][i], left[row][j] = left[row][j], left[row][i]

    for i in range(n):
        idx = i
        for j in range(i + 1, n):
            if diag[j] < diag[idx]:
                idx = j
        if idx != i:
            swap(i, idx)
    for i in range(n - 1):
        idx = i
        for j in range(i + 1, n):
            if diag[j] > diag[idx]:
                idx = j
        if idx != i:
            swap(i, idx)
    if uplo == "L":
        for i in range(n - 2, -1, -1):
            c = cosines[i]
            s = sines[i]
            row_i = left[i]
            row_n = left[i + 1]
            for j in range(n):
                first = row_i[j]
                second = row_n[j]
                row_i[j] = c * first + s * second
                row_n[j] = c * second - s * first
    return diag, left, right_t, info


def _accumulate_bidiagonal_vectors(
    packed: list[list[float]],
    tauq: list[float],
    taup: list[float],
    left: list[list[float]],
    right_t: list[list[float]],
) -> tuple[list[list[float]], list[list[float]]]:
    rows = len(packed)
    cols = len(packed[0])
    size = min(rows, cols)
    upper = rows >= cols
    u = [
        [left[r][c] if r < len(left) else 0.0 for c in range(size)]
        for r in range(rows)
    ]
    vt = [
        [right_t[r][c] if c < len(right_t[r]) else 0.0 for c in range(cols)]
        for r in range(len(right_t))
    ]
    q_count = size if upper else size - 1
    for i in range(q_count - 1, -1, -1):
        start = i if upper else i + 1
        vec = [1.0] + [packed[r][i] for r in range(start + 1, rows)]
        updated = _apply_reflector(u[start:], vec, tauq[i], "L")
        for j, urow in enumerate(updated):
            u[start + j] = urow
    p_count = size - 1 if upper else size
    for i in range(p_count - 1, -1, -1):
        start = i + 1 if upper else i
        vec = [1.0] + packed[i][start + 1 :]
        sub = [row[start:] for row in vt]
        updated = _apply_reflector(sub, vec, taup[i], "R")
        for j, urow in enumerate(updated):
            vt[j][start:] = urow
    return u, vt


def _pca_svd(mat: list[list[float]]) -> tuple[list[list[float]], list[float]]:
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    size = min(rows, cols)
    if size == 0:
        return [], []
    if cols == 1:
        norm = math.sqrt(sum(mat[r][0] * mat[r][0] for r in range(rows)))
        if norm > 0.0:
            return [[mat[r][0] / norm] for r in range(rows)], [norm]
        return [[1.0 if r == 0 else 0.0] for r in range(rows)], [0.0]
    if rows == 1:
        norm = math.sqrt(sum(v * v for v in mat[0]))
        return [[1.0]], [norm]

    if cols == 2:
        qr = _pca_qr_factorization(mat, require_domain=True)
        if qr is not None:
            packed, _tau, q = qr
            f, g, h = packed[0][0], packed[0][1], packed[1][1]
            if math.isfinite(f) and math.isfinite(g) and math.isfinite(h) and f != 0.0 and h != 0.0:
                fa, ha, ga = abs(f), abs(h), abs(g)
                eps = _EPS_F64 * 0.5
                tol = max(10.0, min(100.0, eps**-0.125)) * eps
                minimum = min(fa, ha * (fa / (fa + ga))) / math.sqrt(2.0)
                thresh = max(tol * minimum, 24.0 * _MIN_NORMAL_F64)
                if ga <= thresh:
                    left2 = [[1.0, 0.0], [0.0, 1.0]]
                    sing = [fa, ha]
                    if fa < ha:
                        sing[0], sing[1] = sing[1], sing[0]
                        left2[0][0], left2[0][1] = left2[0][1], left2[0][0]
                        left2[1][0], left2[1][1] = left2[1][1], left2[1][0]
                else:
                    min_s, max_s, csl, snl, _csr, _snr = _pca_triangular_svd(f, g, h)
                    left2 = [[csl, -snl], [snl, csl]]
                    sing = [abs(max_s), abs(min_s)]
                u = [
                    [
                        q[r][0] * left2[0][0] + q[r][1] * left2[1][0],
                        q[r][0] * left2[0][1] + q[r][1] * left2[1][1],
                    ]
                    for r in range(rows)
                ]
                return u, sing

    if 3 <= size <= 25 and max(rows, cols) <= 512:
        threshold = (size * 11) // 6
        if rows >= cols and rows >= threshold:
            route = "qr"
        elif cols > rows and cols >= threshold:
            route = "lq"
        else:
            route = "direct"
        qr_res = _pca_qr_factorization(mat, require_domain=True) if route == "qr" else None
        lq_res = _pca_lq_factorization(mat) if route == "lq" else None
        if not ((route == "qr" and qr_res is None) or (route == "lq" and lq_res is None)):
            if qr_res is not None:
                p_mat = qr_res[0]
                tri = [[p_mat[r][c] if r <= c else 0.0 for c in range(size)] for r in range(size)]
            elif lq_res is not None:
                p_mat = lq_res[0]
                tri = [[p_mat[r][c] if r >= c else 0.0 for c in range(size)] for r in range(size)]
            else:
                tri = mat
            bf = _pca_bidiagonal_factor(tri, require_domain=True)
            if bf is not None:
                packed, diag, offdiag, tauq, taup = bf
                uplo = "U" if len(tri) >= len(tri[0]) else "L"
                s_diag, s_left, s_right_t, info = _small_divide_conquer(diag, offdiag, uplo)
                if info == 0:
                    u, _vt = _accumulate_bidiagonal_vectors(packed, tauq, taup, s_left, s_right_t)
                    if qr_res is not None:
                        u = _matmul(qr_res[2], u)
                    return u, s_diag

    # General fallback: unblocked bidiagonal reduction + QR SVD
    bf = _pca_bidiagonal_factor(mat, require_domain=False)
    if bf is None:
        raise ValueError("Unable to compute SVD.")
    packed, diag, offdiag, tauq, taup = bf
    uplo = "U" if rows >= cols else "L"
    s_diag, s_left, s_right_t, _info = _small_divide_conquer(diag, offdiag, uplo)
    u, _vt = _accumulate_bidiagonal_vectors(packed, tauq, taup, s_left, s_right_t)
    return u, s_diag


def _randomized_pca(
    matrix: list[list[float]],
    center: list[float],
    count: int,
    rng: _Mt19937,
) -> tuple[list[list[float]], list[float]]:
    rows = len(matrix)
    cols = len(matrix[0])
    block = count + 2
    if block >= rows / 1.25 or block >= cols / 1.25:
        centered = [[matrix[r][c] - center[c] for c in range(cols)] for r in range(rows)]
        return _pca_svd(centered)

    def apply(right: list[list[float]]) -> list[list[float]]:
        prod = _matmul(matrix, right)
        w = len(right[0])
        m_r = [0.0] * w
        for k in range(cols):
            ck = center[k]
            rk = right[k]
            for j in range(w):
                m_r[j] += ck * rk[j]
        for r in range(rows):
            pr = prod[r]
            for j in range(w):
                pr[j] -= m_r[j]
        return prod

    def adjoint(right: list[list[float]]) -> list[list[float]]:
        rt = _transpose(right)
        prod = _matmul(rt, matrix)
        w = len(rt)
        t_ones = [sum(rt[i]) for i in range(w)]
        for i in range(w):
            pi = prod[i]
            ti = t_ones[i]
            for j in range(cols):
                pi[j] -= ti * center[j]
        return _transpose(prod)

    def uniform_mat(m: int, n: int) -> list[list[float]]:
        return [[rng.uniform() * 2.0 - 1.0 for _ in range(n)] for _ in range(m)]

    if rows >= cols:
        q = _permuted_lower(apply(uniform_mat(cols, block)))
        for it in range(10):
            q = _permuted_lower(adjoint(q))
            q = apply(q)
            q = _permuted_lower(q) if it < 9 else _pca_orthogonal_matrix(q)
        qt = _transpose(q)
        comp = _matmul(qt, matrix)
        t_ones = [sum(qt[i]) for i in range(block)]
        for i in range(block):
            ci = comp[i]
            ti = t_ones[i]
            for j in range(cols):
                ci[j] -= ti * center[j]
        u_comp, singular = _pca_svd(comp)
        return _matmul(q, u_comp), singular

    start = uniform_mat(block, rows)
    prod = _matmul(start, matrix)
    s_ones = [sum(start[i]) for i in range(block)]
    for i in range(block):
        pi = prod[i]
        si = s_ones[i]
        for j in range(cols):
            pi[j] -= si * center[j]
    q = _permuted_lower(_transpose(prod))
    for it in range(10):
        q = _permuted_lower(apply(q))
        q = adjoint(q)
        q = _permuted_lower(q) if it < 9 else _pca_orthogonal_matrix(q)
    return _pca_svd(apply(q))


def _principal_components(
    columns: list[list[float]],
    terms: int,
    rows: int,
    single_precision: bool,
    rng: _Mt19937,
    contiguous_columns: bool = False,
) -> list[list[float]]:
    n_cols = len(columns)
    count = min(terms, n_cols)
    if count == 0:
        raise ValueError("PLD PCA requires at least one component and one background regressor.")
    if count > rows:
        raise ValueError("PLD PCA needs at least as many cadences as components.")
    if rows * n_cols > 8_000_000:
        raise ValueError("This PLD design matrix exceeds the browser's 8-million-value limit.")
    center = [0.0] * n_cols
    for c_idx, col in enumerate(columns):
        if single_precision:
            s = 0.0
            for v in col:
                s = _fround(s + v)
            center[c_idx] = _fround(s / rows)
        elif contiguous_columns:
            center[c_idx] = _pairwise_sum_f64(col, 0, rows) / rows
        else:
            s = 0.0
            for v in col:
                s += v
            center[c_idx] = s / rows
    matrix = [[columns[c][r] for c in range(n_cols)] for r in range(rows)]
    vectors, _singular = _randomized_pca(matrix, center, count, rng)
    return [[vectors[r][c] for r in range(rows)] for c in range(count)]


def _quantile_from_sorted(sorted_vals: list[float], probability: float) -> float:
    clamped = min(1.0, max(0.0, probability))
    pos = (len(sorted_vals) - 1) * clamped
    low = math.floor(pos)
    high = math.ceil(pos)
    frac = pos - low
    delta = sorted_vals[high] - sorted_vals[low]
    if frac >= 0.5:
        return sorted_vals[high] - delta * (1.0 - frac)
    return sorted_vals[low] + delta * frac


def _spline_columns(time: list[float], terms: int, degree: int) -> list[list[float]]:
    if terms < degree + 1:
        raise ValueError(f"PLD spline_n_knots must be at least {degree + 1} for degree {degree}.")
    n = len(time)
    if n == 0:
        raise ValueError("PLD needs observations at distinct times.")
    sorted_t = sorted(time)
    lo = sorted_t[0]
    hi = sorted_t[-1]
    if not (hi > lo):
        raise ValueError("PLD needs observations at distinct times.")
    inside = terms - degree - 1
    interior = [
        _quantile_from_sorted(sorted_t, (100.0 * ((i + 1) * (1.0 / (inside + 1)))) / 100.0)
        for i in range(inside)
    ]
    full_knots = [lo] * (degree + 1) + interior + [hi] * (degree + 1)
    result = [[0.0] * n for _ in range(terms)]
    for row in range(n):
        xi = time[row]
        interval = degree
        while interval < terms - 1 and xi >= full_knots[interval + 1]:
            interval += 1
        basis = [0.0] * (degree + 1)
        basis[0] = 1.0
        for d in range(1, degree + 1):
            prev = basis[:d]
            basis[0] = 0.0
            for j in range(1, d + 1):
                upper = full_knots[interval + j]
                lower = full_knots[interval + j - d]
                if upper == lower:
                    basis[j] = 0.0
                    continue
                w = prev[j - 1] / (upper - lower)
                basis[j - 1] += w * (upper - xi)
                basis[j] = w * (xi - lower)
        for j in range(degree + 1):
            result[interval - degree + j][row] = basis[j]
    result.append([1.0] * n)
    return result


def _solve_dense_linear_system(matrix: list[list[float]], target: list[float]) -> list[float]:
    n = len(target)
    a = [row[:] for row in matrix]
    b = target[:]
    for col in range(n):
        pivot = col
        best = abs(a[col][col])
        for row in range(col + 1, n):
            v = abs(a[row][col])
            if v > best:
                best = v
                pivot = row
        if a[pivot][col] == 0.0 or not math.isfinite(a[pivot][col]):
            raise ValueError("PLD fit is not finite.")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            b[col], b[pivot] = b[pivot], b[col]
        diag = a[col][col]
        p_row = a[col]
        for row in range(col + 1, n):
            r_row = a[row]
            factor = r_row[col] / diag
            r_row[col] = factor
            for j in range(col + 1, n):
                r_row[j] -= factor * p_row[j]
            b[row] -= factor * b[col]
    x = [0.0] * n
    for row in range(n - 1, -1, -1):
        s = b[row]
        r_row = a[row]
        for j in range(row + 1, n):
            s -= r_row[j] * x[j]
        x[row] = s / r_row[row]
    return x


def _multiply_columns(columns: list[list[float]], coeffs: list[float], rows: int) -> list[float]:
    out = [0.0] * rows
    for col, c in zip(columns, coeffs):
        for r in range(rows):
            out[r] += col[r] * c
    return out


def _fit_coefficients(
    columns: list[list[float]],
    flux: list[float],
    errors: list[float],
    mask: list[bool],
    priors: list[float],
    single_precision_flux: bool,
    single_precision_errors: bool,
) -> list[float]:
    count = len(columns)
    precision = [[0.0] * count for _ in range(count)]
    target = [0.0] * count
    w_col = [0.0] * count
    for row in range(len(flux)):
        if not mask[row]:
            continue
        err = errors[row]
        variance = _fround(err * err) if single_precision_errors else err * err
        ratio = flux[row] / variance
        w_flux = _fround(ratio) if (single_precision_flux and single_precision_errors) else ratio
        for j in range(count):
            cj = columns[j][row]
            w_col[j] = cj / variance
            target[j] += cj * w_flux
        for i in range(count):
            ci = columns[i][row]
            p_i = precision[i]
            for j in range(count):
                p_i[j] += ci * w_col[j]
    for i in range(count):
        precision[i][i] += 1.0 / (priors[i] * priors[i])
    coeffs = _solve_dense_linear_system(precision, target)
    if any(not math.isfinite(v) for v in coeffs):
        raise ValueError("PLD fit is not finite.")
    return coeffs


def _sigma_clip(residuals: list[float], sigma: float) -> list[bool]:
    n = len(residuals)
    clipped = [False] * n
    for _ in range(5):
        sample = [residuals[r] for r in range(n) if not clipped[r]]
        center = _median(sample)
        limit = sigma * _population_std(sample)
        lo = center - limit
        hi = center + limit
        changed = False
        for r in range(n):
            if not clipped[r]:
                v = residuals[r]
                if not math.isfinite(v) or v < lo or v > hi:
                    clipped[r] = True
                    changed = True
        if not changed:
            break
    return clipped


def pld_extract_core(
    time: list[float],
    pixel_values: list[float],
    pixel_errors: list[float],
    values_is_f32: bool,
    errors_is_f32: bool,
    width: int,
    height: int,
    cadence_rows: list[int],
    pipeline_mask: list[bool],
    mission: str,
    pld_order: int,
    pca_components: int,
    random_seed: int,
) -> tuple[list[float], list[float]]:
    """Extract PLD-corrected flux and fluxError matching Lightkurve's PLDCorrector."""
    if width <= 0 or height <= 0:
        raise ValueError("Pixel frame dimensions must be positive.")
    frame_size = width * height
    n = len(time)
    if len(cadence_rows) != n:
        raise ValueError("Pixel rows and observation times are not aligned.")
    if n == 0:
        raise ValueError("PLD has no cadences with valid flux and uncertainties.")
    n_vals = len(pixel_values)
    if n_vals == 0 or len(pixel_errors) != n_vals:
        raise ValueError("PLD requires pixel flux values and uncertainties of matching length.")
    for r in cadence_rows:
        if r < 0 or (r + 1) * frame_size > n_vals:
            raise ValueError("Cadence row index is out of bounds for pixel cube.")
    if pld_order < 0 or pca_components < 0:
        raise ValueError("PLD order, PCA, spline, clipping, or iteration settings are invalid.")

    image = _median_image(pixel_values, values_is_f32, frame_size, cadence_rows)
    aperture = _threshold_pld_pixels(image, width, height, 3.0, True)
    if not aperture:
        raise ValueError("The PLD source aperture is empty.")

    indices: list[int] = []
    raw_flux: list[float] = []
    raw_errors: list[float] = []
    for idx, row in enumerate(cadence_rows):
        offset = row * frame_size
        all_zero = True
        for p in range(frame_size):
            if pixel_values[offset + p] != 0.0:
                all_zero = False
                break
        if all_zero:
            continue
        s = 0.0
        var = 0.0
        fin_f = False
        fin_e = False
        for p in aperture:
            val = pixel_values[offset + p]
            err = pixel_errors[offset + p]
            if not math.isnan(val):
                s = _fround(s + val) if values_is_f32 else (s + val)
                if math.isfinite(val):
                    fin_f = True
            if not math.isnan(err):
                e2 = _fround(err * err) if errors_is_f32 else (err * err)
                var = _fround(var + e2) if errors_is_f32 else (var + e2)
                if math.isfinite(err):
                    fin_e = True
        if not fin_f or not fin_e or math.isnan(s) or math.isnan(var):
            continue
        if not math.isfinite(s) or not math.isfinite(var) or var <= 0.0:
            raise ValueError("PLD requires finite flux and positive aperture uncertainties.")
        if not math.isfinite(time[idx]):
            raise ValueError("PLD requires finite observation times.")
        indices.append(idx)
        raw_flux.append(s)
        sv = math.sqrt(var)
        raw_errors.append(_fround(sv) if errors_is_f32 else sv)

    if not indices:
        raise ValueError("PLD has no cadences with valid flux and uncertainties.")

    n_ret = len(indices)
    flux = raw_flux
    errors = raw_errors
    ret_time = [time[i] for i in indices]
    rows = [cadence_rows[i] for i in indices]

    retained_image = _median_image(pixel_values, values_is_f32, frame_size, rows)
    is_k2 = mission == "K2"
    order = (3 if is_k2 else 1) if pld_order == 0 else pld_order
    components = (16 if is_k2 else 3) if pca_components == 0 else pca_components
    degree = 5
    knots = n_ret // 50
    iterations = 5
    sigma = 5.0

    pld_pixels = _threshold_pld_pixels(retained_image, width, height, 3.0, True) if is_k2 else []
    bg_source = set(_threshold_pld_pixels(retained_image, width, height, 0.0, False))
    background_pixels = [i for i in range(frame_size) if i not in bg_source]

    _preflight_design(n_ret, knots, order, components, len(pld_pixels), len(background_pixels))

    rng = _Mt19937(random_seed)
    bg_divisor: list[float] | None = None
    if is_k2:
        bg_divisor = []
        for row in rows:
            offset = row * frame_size
            s = 0.0
            for p in background_pixels:
                v = pixel_values[offset + p]
                v0 = 0.0 if math.isnan(v) else v
                s = _fround(s + v0) if values_is_f32 else (s + v0)
            bg_divisor.append(s)

    bg_regs = _read_regressors(
        pixel_values, values_is_f32, frame_size, rows, background_pixels, bg_divisor
    )
    background = _principal_components(bg_regs, components, n_ret, values_is_f32, rng, False)
    spline = _spline_columns(ret_time, knots, degree)

    prior_sigma = (
        _fround(_float32_population_std(flux) * 10.0)
        if values_is_f32
        else (_population_std(flux) * 10.0)
    )
    if not (prior_sigma > 0.0) or not math.isfinite(prior_sigma):
        raise ValueError("PLD needs nonzero finite flux variation to define its coefficient priors.")

    pixel_columns: list[list[float]] = []
    priors: list[float] = []
    if pld_pixels:
        raw_regs = _read_regressors(
            pixel_values, values_is_f32, frame_size, rows, pld_pixels, flux
        )
        base = _principal_components(raw_regs, components, n_ret, values_is_f32, rng, False)
        for power in range(1, order + 1):
            expanded = _products(base, power, n_ret)
            reduced = _principal_components(expanded, components, n_ret, False, rng, True)
            pixel_columns.extend(reduced)
            prior_val = prior_sigma / components
            priors.extend([prior_val] * len(reduced))

    columns = pixel_columns + background + spline
    if len(columns) > 2048:
        raise ValueError("PLD fit exceeds the browser's 2,048-column limit.")
    priors.extend([prior_sigma] * len(background))
    priors.extend([prior_sigma] * len(spline))

    outliers = [False] * n_ret
    coefficients: list[float] = []
    for _ in range(iterations):
        fit_mask = [not o for o in outliers]
        if not any(fit_mask):
            raise ValueError("No cadences remain in the PLD fit.")
        coefficients = _fit_coefficients(
            columns, flux, errors, fit_mask, priors, values_is_f32, errors_is_f32
        )
        model = _multiply_columns(columns, coefficients, n_ret)
        residuals = [flux[r] - model[r] for r in range(n_ret)]
        clipped = _sigma_clip(residuals, sigma)
        outliers = [outliers[r] or clipped[r] for r in range(n_ret)]

    raw_model = _multiply_columns(columns, coefficients, n_ret)
    model_median = _median(raw_model)
    model_centered = [v - model_median for v in raw_model]

    spline_offset = len(pixel_columns) + len(background)
    spline_model = _multiply_columns(spline, coefficients[spline_offset:], n_ret)
    trend_median = _median(spline_model)

    corrected = [
        flux[r] - model_centered[r] + (spline_model[r] - trend_median) for r in range(n_ret)
    ]
    corrected_errors = [
        math.sqrt((_fround(e * e) if errors_is_f32 else (e * e)) + 0.0) for e in errors
    ]

    out_flux = [math.nan] * n
    out_err = [math.nan] * n
    for row_idx, orig_idx in enumerate(indices):
        out_flux[orig_idx] = corrected[row_idx]
        out_err[orig_idx] = corrected_errors[row_idx]
    return out_flux, out_err


def _decode_float_list(descriptor: dict[str, Any]) -> tuple[list[float], bool]:
    dtype = descriptor["dtype"]
    is_f32 = dtype == "float32"
    raw = descriptor["values"]
    if is_f32:
        out = [math.nan if v is None else _fround(float(v)) for v in raw]
    else:
        out = [math.nan if v is None else float(v) for v in raw]
    return out, is_f32


def prepare_benchmark_callable(
    data: dict[str, Any], options: dict[str, Any]
) -> Callable[[], dict[str, list[float]]]:
    """Decode benchmark dataset once outside timing and return a zero-arg callable."""
    frames = data.get("pixelFrames")
    if frames is None:
        raise ValueError("PLD requires a target pixel file.")
    if frames.get("errors") is None:
        raise ValueError("PLD requires pixel flux uncertainties (FLUX_ERR).")

    time_arr, _ = _decode_float_list(data["time"])
    pixel_values, values_is_f32 = _decode_float_list(frames["values"])
    pixel_errors, errors_is_f32 = _decode_float_list(frames["errors"])
    width = int(frames["width"])
    height = int(frames["height"])
    cadence_rows = [int(v) for v in frames["cadenceRows"]["values"]]
    raw_mask = frames.get("pipelineMask")
    pipeline_mask = [bool(v) for v in raw_mask] if raw_mask is not None else []
    mission = str(data.get("mission") or "")

    pld_order = int(options["pld_order"]) if options.get("pld_order") is not None else 0
    pca_components = (
        int(options["pca_components"]) if options.get("pca_components") is not None else 0
    )
    random_seed = int(options.get("random_seed", 42))

    def _run() -> dict[str, list[float]]:
        out_flux, out_err = pld_extract_core(
            time_arr,
            pixel_values,
            pixel_errors,
            values_is_f32,
            errors_is_f32,
            width,
            height,
            cadence_rows,
            pipeline_mask,
            mission,
            pld_order,
            pca_components,
            random_seed,
        )
        return {"flux": out_flux, "fluxError": out_err}

    return _run

# >>> fast-anything: pld_core.pld_extract_core >>>
# Uses the verified Rust port. FAST_ANYTHING_DISABLE=1 runs the Python above instead.
# Undo with:  fast-anything disable pld_core.pld_extract_core
def _fast_anything_load():
    import os, sys
    if os.environ.get("FAST_ANYTHING_DISABLE"):
        return None
    lib = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fast/lib"))
    if lib not in sys.path:
        sys.path.append(lib)
    try:
        from fa_pld_core_pld_extract_core import pld_extract_core
    except ImportError:
        return None
    return pld_extract_core
pld_extract_core = _fast_anything_load() or pld_extract_core
del _fast_anything_load
# <<< fast-anything: pld_core.pld_extract_core <<<
