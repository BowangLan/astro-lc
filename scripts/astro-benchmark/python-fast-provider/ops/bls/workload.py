"""Representative workload for fast-anything profiling and call recording of bls_search_core."""

from __future__ import annotations

import json
from pathlib import Path

from bls_core import _decode_float_list, bls_search_core


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    dataset_path = repo_root / ".cache" / "astro-benchmark" / "datasets" / "tess-curve-4096.json"
    with dataset_path.open(encoding="utf-8") as fh:
        data = json.load(fh)

    time_vals = _decode_float_list(data["time"])
    flux_vals = _decode_float_list(data["flux"])
    flux_err_vals = _decode_float_list(data["fluxError"])

    # Full benchmark case (bls-tess-grid1024)
    p, pw, tt, dur = bls_search_core(
        time_vals,
        flux_vals,
        flux_err_vals,
        0.5,
        10.0,
        13.942176829845456,
        [0.1, 0.2],
    )
    assert len(p) == 1024 and max(pw) > 0.0

    # Additional smaller real-data calls (weighted and unweighted) for diverse verification coverage
    p2, pw2, tt2, dur2 = bls_search_core(
        time_vals[:512],
        flux_vals[:512],
        flux_err_vals[:512],
        0.4,
        2.0,
        2.0,
        [0.05, 0.1],
    )
    assert len(p2) >= 2 and max(pw2) > 0.0

    p3, pw3, tt3, dur3 = bls_search_core(
        time_vals[:512],
        flux_vals[:512],
        [],
        0.4,
        2.0,
        2.0,
        [0.05, 0.1],
    )
    assert len(p3) >= 2 and max(pw3) > 0.0


if __name__ == "__main__":
    main()
