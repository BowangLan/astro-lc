"""Workload script for fast-anything scan/port/bench of lomb_scargle_core."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
DATASET_PATH = REPO_ROOT / ".cache" / "astro-benchmark" / "datasets" / "tess-curve-4096.json"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lomb_scargle_core import lomb_scargle_core


def main() -> None:
    with open(DATASET_PATH, encoding="utf-8") as fh:
        data = json.load(fh)

    time_vals = [float(v) for v in data["time"]["values"]]
    flux_vals = [float(v) for v in data["flux"]["values"]]
    span = time_vals[-1] - time_vals[0]

    # Exact benchmark case options for lomb-scargle-tess-grid1024
    min_period = 0.5
    max_period = 10.0
    step = (1.0 / min_period - 1.0 / max_period) / (1024 - 0.5)
    freq_factor = step * 5.0 * span

    for _ in range(4):
        p1, pw1 = lomb_scargle_core(time_vals, flux_vals, min_period, max_period, freq_factor)
        assert len(p1) == 1024 and len(pw1) == 1024

    # Also include a slightly different period range for diversity
    p2, pw2 = lomb_scargle_core(time_vals, flux_vals, 0.75, 8.0, freq_factor * 1.5)
    assert len(p2) > 100 and len(pw2) == len(p2)


if __name__ == "__main__":
    main()
