"""Generate offline flatten fixtures using the repo's locked reference dependencies.

Run: apps/api/.venv/bin/python apps/web/tests/fixtures/generate-flatten-reference.py
Reference only; browser processing uses the independent TypeScript implementation.
Upstream: https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
"""

import importlib.metadata
import json
from pathlib import Path

import lightkurve as lk
import numpy as np

cases = []
for name in ["smooth", "transit-and-flare", "gapped", "one-iteration"]:
    i = np.arange(96)
    time = i * 0.02 + 0.001 * np.sin(i * 0.7)
    if name == "gapped":
        time[48:] += 3
    flux = 100 + 0.7 * time + 0.06 * time**2 + 0.004 * np.sin(i * 1.3)
    if name in ["transit-and-flare", "gapped", "one-iteration"]:
        flux[25:28] -= 1
        flux[62] += 12
        flux[0] += 15
        flux[-1] -= 10
    error = 0.02 + 0.001 * np.cos(i * 0.2)
    options = {"window_length": 11, "polyorder": 2, "niters": 1 if name == "one-iteration" else 3}
    flat, trend = lk.LightCurve(time=time, flux=flux, flux_err=error).flatten(return_trend=True, **options)
    cases.append({"name": name, "time": time.tolist(), "flux": flux.tolist(), "fluxError": error.tolist(), "options": options, "trend": trend.flux.value.tolist(), "flat": flat.flux.value.tolist(), "flatError": flat.flux_err.value.tolist()})

result = {"packages": {name: importlib.metadata.version(name) for name in ["lightkurve", "astropy", "numpy", "scipy"]}, "cases": cases}
Path(__file__).with_name("flatten-reference.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
