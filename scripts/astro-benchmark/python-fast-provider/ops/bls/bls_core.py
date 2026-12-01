# Adapted from Astropy fast BLS (BSD-3-Clause).
# https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/bls/bls.c
# https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/bls/core.py
# Upstream license texts are preserved in this operation directory.
"""Pure Python BLS periodogram core for fast-anything PyO3 acceleration."""

from __future__ import annotations

import math
import struct
from typing import Callable


def _decode_float_list(descriptor: dict) -> list[float]:
    dtype = descriptor["dtype"]
    raw = descriptor["values"]
    if dtype == "float32":
        return [
            math.nan if v is None else struct.unpack("<f", struct.pack("<f", float(v)))[0]
            for v in raw
        ]
    return [math.nan if v is None else float(v) for v in raw]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def bls_search_core(
    time: list[float],
    flux: list[float],
    flux_error: list[float],
    min_period: float,
    max_period: float,
    frequency_factor: float,
    durations: list[float],
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Astropy-compatible fast BLS periodogram search."""
    n = len(time)
    if n < 5:
        raise ValueError("Period search needs at least five usable observations.")
    if len(flux) != n or (len(flux_error) != 0 and len(flux_error) != n):
        raise ValueError("Flux input columns must have matching lengths.")

    isfinite = math.isfinite
    for i in range(n):
        ti = time[i]
        fi = flux[i]
        if not isfinite(ti) or not isfinite(fi):
            raise ValueError("Period search requires finite time and flux values.")
        if i > 0 and ti < time[i - 1]:
            raise ValueError("Period search requires timestamps sorted in ascending order.")

    f0 = flux[0]
    constant = True
    for i in range(1, n):
        if flux[i] != f0:
            constant = False
            break
    if constant:
        raise ValueError("This flux layer is constant; there is no periodic signal to search.")

    t0 = time[0]
    span = time[n - 1] - t0
    if not (span > 0.0) or not isfinite(span):
        raise ValueError("Period search needs observations at different times.")

    if len(durations) == 0:
        raise ValueError("Transit durations must be finite positive values in days.")
    shortest = math.inf
    longest = -math.inf
    for d in durations:
        if not (d > 0.0) or not isfinite(d):
            raise ValueError("Transit durations must be finite positive values in days.")
        if d < shortest:
            shortest = d
        if d > longest:
            longest = d

    if (
        not (min_period > 0.0)
        or not (max_period > min_period)
        or not isfinite(min_period + max_period)
    ):
        raise ValueError(
            "Maximum period must exceed the positive minimum period. Set a wider range or load a longer observation."
        )
    if not (frequency_factor > 0.0) or not isfinite(frequency_factor):
        raise ValueError("Frequency factor must be finite and positive.")
    if shortest >= min_period:
        raise ValueError("The shortest transit duration must be below the minimum period.")

    span_sq = span * span
    if not (span_sq > 0.0) or not isfinite(span_sq):
        raise ValueError("Period search needs observations at different times.")

    step = (frequency_factor * shortest) / span_sq
    if not (step > 0.0) or not isfinite(step):
        raise ValueError("Frequency factor must be finite and positive.")

    inv_min = 1.0 / min_period
    inv_max = 1.0 / max_period
    raw_count = (inv_min - inv_max) / step
    if not isfinite(raw_count) or raw_count < 1.0:
        raise ValueError(
            "This grid has fewer than two trial periods. Reduce the frequency factor or widen the period range."
        )
    if raw_count > 75000.0:
        raise ValueError("Search is too large.")
    count = 1 + math.floor(raw_count)
    if count < 2:
        raise ValueError(
            "This grid has fewer than two trial periods. Reduce the frequency factor or widen the period range."
        )
    if count > 75000 or count * n > 250_000_000:
        raise ValueError("Search is too large.")

    periods = [1.0 / (inv_min - step * float(i)) for i in range(count)]
    for p in periods:
        if not isfinite(p) or not (p > 0.0):
            raise ValueError("Invalid trial period generated.")

    weighted = len(flux_error) == n
    if weighted:
        for fe in flux_error:
            if not (isfinite(fe) and fe > 0.0):
                weighted = False
                break

    if weighted:
        weights = [1.0 / (fe * fe) for fe in flux_error]
    else:
        weights = [1.0] * n

    weight_sum = 0.0
    for w in weights:
        weight_sum += w
    if not isfinite(weight_sum) or not (weight_sum > 0.0):
        raise ValueError("Flux uncertainties are too small for a stable weighted search.")

    baseline = _median(flux)
    centered = [v - baseline for v in flux]

    mean_num = 0.0
    for i in range(n):
        mean_num += centered[i] * weights[i]
    mean = mean_num / weight_sum

    variance = 0.0
    for i in range(n):
        diff = centered[i] - mean
        variance += weights[i] * (diff * diff)
    if not (variance > 0.0) or not isfinite(variance):
        raise ValueError("This flux layer is constant; there is no periodic signal to search.")

    eps = 2.220446049250313e-16
    oversample = 10
    if shortest < eps or longest > periods[0]:
        raise ValueError(
            "BLS durations must be at least machine epsilon and not exceed any trial period."
        )

    bin_duration = shortest / oversample
    max_bins_f = math.ceil(periods[-1] / bin_duration) + oversample
    if not isfinite(max_bins_f) or max_bins_f > 100000:
        raise ValueError(
            "BLS phase grid exceeds 100,000 bins per period. Reduce maximum period or increase the shortest transit duration."
        )
    max_bins = int(max_bins_f)

    rel_time = [t - t0 for t in time]

    total = 0.0
    w_sum = 0.0
    for i in range(n):
        total += centered[i] * weights[i]
        w_sum += weights[i]

    floor = math.floor
    ceil = math.ceil
    trunc = math.trunc
    fmod = math.fmod

    widths = [floor(d / bin_duration + 0.5) for d in durations]

    sum_arr = [0.0] * (max_bins + 1)
    cnt_arr = [0.0] * (max_bins + 1)
    power = [0.0] * count
    duration = [0.0] * count
    transit_time = [0.0] * count

    for trial in range(count):
        period = periods[trial]
        bins = ceil(period / bin_duration) + oversample
        for k in range(bins + 1):
            sum_arr[k] = 0.0
            cnt_arr[k] = 0.0
        for i in range(n):
            ti = rel_time[i]
            phase = ti - period * floor(ti / period)
            b = trunc(phase / bin_duration) + 1
            if 0 <= b <= bins:
                sum_arr[b] += centered[i] * weights[i]
                cnt_arr[b] += weights[i]
        end = bins - oversample
        for m in range(1, oversample + 1):
            sum_arr[end] = sum_arr[m]
            cnt_arr[end] = cnt_arr[m]
            end += 1
        for m in range(1, bins + 1):
            sum_arr[m] += sum_arr[m - 1]
            cnt_arr[m] += cnt_arr[m - 1]

        best = -math.inf
        best_dur = 0.0
        best_tt = 0.0
        for width in widths:
            limit = bins - width + 1
            if limit <= 0:
                continue
            for start in range(limit):
                inside_sum = sum_arr[start + width] - sum_arr[start]
                inside_weight = cnt_arr[start + width] - cnt_arr[start]
                outside_sum = total - inside_sum
                outside_weight = w_sum - inside_weight
                if inside_weight < eps or outside_weight < eps:
                    continue
                inside_mean = inside_sum / inside_weight
                outside_mean = outside_sum / outside_weight
                depth = outside_mean - inside_mean
                score = 0.5 * inside_weight * depth * depth
                if outside_mean >= inside_mean and score > best:
                    best = score
                    dur_val = width * bin_duration
                    best_dur = dur_val
                    best_tt = fmod(start * bin_duration + 0.5 * dur_val, period)
        power[trial] = best
        duration[trial] = best_dur
        transit_time[trial] = best_tt + t0

    best_power = power[0]
    for p in power[1:]:
        if p > best_power:
            best_power = p
    if not (best_power > 0.0):
        raise ValueError("No finite positive-power period was found for this flux layer.")

    return periods, power, transit_time, duration


def prepare_benchmark_callable(data: dict, options: dict) -> Callable[[], dict[str, list[float]]]:
    """Decode benchmark dataset once and return a zero-arg callable for timing."""
    if options.get("flatten"):
        raise ValueError("Flattening inside periodogram.bls is not enabled in bls_core.")

    time_vals = _decode_float_list(data["time"])
    flux_vals = _decode_float_list(data["flux"])
    flux_err_desc = data.get("fluxError")
    flux_err_vals = _decode_float_list(flux_err_desc) if flux_err_desc is not None else []

    durations = [float(d) for d in options["durations"]]
    frequency_factor = float(options["frequencyFactor"])

    min_period_opt = options.get("minimumPeriod")
    max_period_opt = options.get("maximumPeriod")
    if min_period_opt is None or max_period_opt is None:
        gaps = [time_vals[i] - time_vals[i - 1] for i in range(1, len(time_vals)) if time_vals[i] > time_vals[i - 1]]
        cadence = _median(gaps)
        longest = max(durations)
        span = time_vals[-1] - time_vals[0]
        min_period = float(min_period_opt) if min_period_opt is not None else max(4.0 * cadence, longest + cadence)
        max_period = float(max_period_opt) if max_period_opt is not None else span / 3.0
    else:
        min_period = float(min_period_opt)
        max_period = float(max_period_opt)

    def run() -> dict[str, list[float]]:
        period, power, transit_time, duration = bls_search_core(
            time_vals,
            flux_vals,
            flux_err_vals,
            min_period,
            max_period,
            frequency_factor,
            durations,
        )
        return {
            "period": period,
            "power": power,
            "transitTime": transit_time,
            "duration": duration,
        }

    return run

# >>> fast-anything: bls_core.bls_search_core >>>
# Uses the verified Rust port. FAST_ANYTHING_DISABLE=1 runs the Python above instead.
# Undo with:  fast-anything disable bls_core.bls_search_core
def _fast_anything_load():
    import os, sys
    if os.environ.get("FAST_ANYTHING_DISABLE"):
        return None
    lib = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fast/lib"))
    if lib not in sys.path:
        sys.path.append(lib)
    try:
        from fa_bls_core_bls_search_core import bls_search_core
    except ImportError as exc:
        raise ImportError(
            "Missing bls PyO3 extension; run python3 scripts/astro-benchmark/"
            "python-fast-provider/build-owned-ports.py bls, or set FAST_ANYTHING_DISABLE=1 "
            "to explicitly use the Python reference."
        ) from exc
    return bls_search_core
bls_search_core = _fast_anything_load() or bls_search_core
del _fast_anything_load
# <<< fast-anything: bls_core.bls_search_core <<<
