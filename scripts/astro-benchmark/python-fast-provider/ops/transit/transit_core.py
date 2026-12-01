"""Known-period workflow using the existing flatten and shared bin PyO3 kernels.

Source float32 measurements are decoded exactly before float64 computation, as
in the frontend contract. FITS >f4 selects float64 filtering in native SciPy too.
Only input decoding/settings are prepared here; all five scientific stages and
their result construction execute inside the returned callable.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

OPS = Path(__file__).resolve().parent.parent
for operation in ("flatten", "bin"):
    sys.path.insert(0, str(OPS / operation))
import flatten_core
import bin_core


def python_transit_from_flattened_core(time, flux, flux_error, source_indices,
                                     exclude_time_ranges, outlier_sigma, period, epoch, bin_size):
    """Explicit Python reference; never an automatic native fallback."""
    bin_core._validate(time, flux, flux_error, source_indices)
    if any(time[i] < time[i - 1] for i in range(1, len(time))):
        raise ValueError("Transit workflow requires sorted input times.")
    for start, end in exclude_time_ranges:
        if not math.isfinite(start + end) or end < start:
            raise ValueError("Excluded time ranges need finite, ordered bounds.")
    if not math.isfinite(outlier_sigma) or outlier_sigma <= 0:
        raise ValueError("Outlier sigma must be finite and positive.")
    flattened = {"time": time[:], "flux": flux[:], "fluxError": flux_error[:], "sourceIndices": source_indices[:]}

    def select(curve, rows):
        return {name: [values[i] for i in rows] for name, values in curve.items()}

    masked = select(flattened, [i for i, value in enumerate(time)
                               if not any(start <= value <= end for start, end in exclude_time_ranges)])
    values = masked["flux"]
    rejected = [not math.isfinite(value) for value in values]
    for _ in range(5):
        samples = sorted(value for i, value in enumerate(values) if not rejected[i])
        if not samples:
            break
        middle = len(samples) // 2
        center = samples[middle] if len(samples) % 2 else samples[middle - 1] / 2 + samples[middle] / 2
        mean_offset = 0.0
        for value in samples:
            mean_offset += (value - center) / len(samples)
        variance = 0.0
        for value in samples:
            delta = value - center - mean_offset
            variance += delta * delta / len(samples)
        limit = outlier_sigma * math.sqrt(variance)
        changed = False
        for i, value in enumerate(values):
            if not rejected[i] and abs(value - center) > limit:
                rejected[i] = True
                changed = True
        if not changed:
            break
    clipped = select(masked, [i for i, reject in enumerate(rejected) if not reject])
    folded = bin_core.python_fold_lightcurve_core(clipped["time"], clipped["flux"], clipped["fluxError"], clipped["sourceIndices"], period, epoch)
    binned = bin_core.python_bin_lightcurve_core(folded["time"], folded["flux"], folded["fluxError"], folded["sourceIndices"], bin_size)
    folded.update(period=period, epoch=epoch)
    return {"flattened": flattened, "masked": masked, "clipped": clipped, "folded": folded, "binned": binned}


if os.environ.get("FAST_ANYTHING_DISABLE"):
    transit_from_flattened_core = python_transit_from_flattened_core
else:
    from bin_core import transit_from_flattened_core
    for function in (flatten_core.flatten_lightcurve_core, transit_from_flattened_core):
        if not function.__module__.startswith("fa_"):
            raise RuntimeError("Transit workflow requires compiled PyO3 flatten and selection/bin kernels.")


def prepare_benchmark_callable(data, options):
    time = flatten_core._decode_float_list(data["time"])
    flux = flatten_core._decode_float_list(data["flux"])
    errors = flatten_core._decode_float_list(data["fluxError"]) if data.get("fluxError") is not None else [math.nan] * len(time)
    indices = [int(value) for value in data["sourceIndices"]["values"]]
    window = options["windowLength"]
    if isinstance(window, bool) or int(window) != window:
        raise ValueError("Flatten window must be an odd integer between 3 and 1001 cadences.")
    settings = (options["excludeTimeRanges"], float(options["outlierSigma"]), float(options["period"]), float(options["epoch"]), float(options["binSize"]))

    def run():
        # No science is performed in preparation. Even the full flatten output
        # tuple and every native-to-Python stage conversion are inside timing.
        flattened_flux, flattened_errors, _trend = flatten_core.flatten_lightcurve_core(time, flux, errors, int(window), 2, 5, 3, 3.0)
        return transit_from_flattened_core(time, flattened_flux, flattened_errors, indices, *settings)

    return run
