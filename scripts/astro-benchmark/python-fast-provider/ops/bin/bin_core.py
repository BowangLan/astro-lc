"""Equal-duration binning: Python reference and an explicit PyO3 Rust implementation.

Reference behavior: production bin-lightcurve.ts and Lightkurve 2.6.0 (MIT).
https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
Compensated folding setup follows Astropy 8.0.3 (BSD-3-Clause):
Copyright (c) 2011-2026, Astropy Developers.
https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/time/utils.py
https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/sampled.py
License texts are in the repository crates/astro-lightcurve directory.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys


def _validate(time, flux, flux_error, source_indices):
    if len(flux) != len(time) or len(source_indices) != len(time) or (flux_error is not None and len(flux_error) != len(time)):
        raise ValueError("Light-curve columns must have aligned lengths.")
    if len(time) > 0xffffffff:
        raise ValueError("Cadence membership exceeds uint32 capacity.")
    if not all(math.isfinite(t) for t in time):
        raise ValueError("Light-curve times must be finite.")
    if any(not isinstance(index, int) or index < 0 or index > 0xffffffff for index in source_indices):
        raise ValueError("Source indices must fit uint32.")


def bin_lightcurve_core(time, flux, flux_error, source_indices, bin_size):
    if not math.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("Bin size must be finite and positive, in days.")
    _validate(time, flux, flux_error, source_indices)
    if any(time[i] < time[i - 1] for i in range(1, len(time))):
        raise ValueError("Binning requires sorted times.")
    n = len(time)
    start = time[0] if n else 0.0
    span = (time[-1] - start) / bin_size if n else 0.0
    if not math.isfinite(span) or span > 100_000:
        raise ValueError("Choose a larger bin size (maximum 100,000 bins).")
    size = max(1, math.ceil(span)) if n else 0
    out_flux = [math.nan] * size
    out_error = [math.nan] * size
    counts = [0] * size
    offsets = [0] * (size + 1)
    use_errors = flux_error is not None and any(math.isfinite(e) for e in flux_error)
    row = 0
    for bin_index in range(size):
        offsets[bin_index] = row
        end = start + (bin_index + 1) * bin_size
        first = row
        total = error_squares = 0.0
        finite = finite_errors = 0
        while row < n and (time[row] <= end or bin_index == size - 1):
            if math.isfinite(flux[row]):
                total += flux[row]
                finite += 1
            if flux_error is not None and math.isfinite(flux_error[row]):
                error_squares += flux_error[row] * flux_error[row]
                finite_errors += 1
            row += 1
        counts[bin_index] = row - first
        if finite:
            out_flux[bin_index] = total / finite
        if use_errors:
            if finite_errors:
                out_error[bin_index] = math.sqrt(error_squares / finite_errors)
        elif finite:
            variance = 0.0
            for value in flux[first:row]:
                if math.isfinite(value):
                    delta = value - out_flux[bin_index]
                    variance += delta * delta
            out_error[bin_index] = math.sqrt(variance / finite)
    offsets[size] = row
    return {"time": [start + (i + 0.5) * bin_size for i in range(size)],
            "flux": out_flux, "fluxError": out_error, "counts": counts,
            "memberOffsets": offsets, "memberSourceIndices": source_indices[:],
            "binStart": start, "binSize": bin_size}


def _two_sum(a, b):
    total = a + b
    b_virtual = total - a
    a_virtual = total - b_virtual
    return total, a - a_virtual + (b - b_virtual)


def _split(value):
    c = 134217729 * value
    big = c - value
    high = c - big
    return high, value - high


def _two_product(a, b):
    product = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    error = product - ah * bh
    error -= al * bh
    error -= ah * bl
    return product, al * bl - error


def _round_even(value):
    lower = math.floor(value)
    if value - lower == 0.5:
        return float(lower + (0 if lower % 2 == 0 else 1))
    return math.copysign(float(round(value)), value)


def _day_parts(a, b=0.0, divisor=None):
    total, error = _two_sum(a, b)
    if divisor is not None:
        quotient = total / divisor
        product, product_error = _two_product(quotient, divisor)
        difference, difference_error = _two_sum(total, -product)
        difference_error += error
        difference_error -= product_error
        total, error = _two_sum(quotient, (difference + difference_error) / divisor)
    day = _round_even(total)
    fraction, check = _two_sum(total - day, error)
    sign = math.copysign(1.0, check) if check else check
    excess = _round_even(fraction if fraction * sign != 0.5 else fraction + 2 * check)
    day += excess
    return day, total - day + error


def fold_lightcurve_core(time, flux, flux_error, source_indices, period, epoch):
    _validate(time, flux, flux_error, source_indices)
    seconds = period * 86400
    if not math.isfinite(seconds) or period <= 0 or not math.isfinite(epoch):
        raise ValueError("Folding requires a finite positive period and finite epoch.")
    epoch_day, epoch_fraction = _day_parts(epoch)
    half = seconds / 2
    phases = []
    for value in time:
        td, tf = _day_parts(value)
        day, fraction = _day_parts(td - epoch_day, tf - epoch_fraction)
        elapsed = day * 86400 + fraction * 86400
        remainder = math.fmod(elapsed + 0.0 + half, seconds)
        if remainder < 0:
            remainder += seconds
        day, fraction = _day_parts(remainder - half, divisor=86400)
        phase = day + fraction
        if not math.isfinite(phase):
            raise ValueError("Folding produced a nonfinite phase.")
        phases.append(phase)
    order = sorted(range(len(time)), key=lambda i: (phases[i], i))
    return {"time": [phases[i] for i in order], "flux": [flux[i] for i in order],
            "originalTime": [time[i] for i in order],
            "fluxError": [flux_error[i] for i in order] if flux_error is not None else None,
            "sourceIndices": [source_indices[i] for i in order]}


python_bin_lightcurve_core = bin_lightcurve_core
python_fold_lightcurve_core = fold_lightcurve_core
if not os.environ.get("FAST_ANYTHING_DISABLE"):
    sys.path.insert(0, str(Path(__file__).resolve().parent / ".fast/lib"))
    try:
        from fa_bin_core_bin_lightcurve_core import bin_lightcurve_core, fold_lightcurve_core, transit_from_flattened_core, implementation_version
    except ImportError as error:
        raise ImportError("Missing bin PyO3 extension. Run build_native.py --operation bin, or set FAST_ANYTHING_DISABLE=1 for the explicit Python reference.") from error


def prepare_benchmark_callable(data, options):
    def floats(descriptor):
        # Values already encode exact represented float32/float64 source values.
        return [math.nan if value is None else float(value) for value in descriptor["values"]]
    time = floats(data["time"])
    flux = floats(data["flux"])
    errors = floats(data["fluxError"]) if data.get("fluxError") is not None else None
    indices = [int(value) for value in data["sourceIndices"]["values"]]
    folded = fold_lightcurve_core(time, flux, errors, indices, float(options["period"]), float(options["epoch"]))
    bin_size = float(options["binSize"])
    return lambda: bin_lightcurve_core(folded["time"], folded["flux"], folded["fluxError"], folded["sourceIndices"], bin_size)
