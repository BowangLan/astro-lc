"""Representative workload for fast-anything scan/port/bench on lightcurve.flatten."""

from __future__ import annotations

import json
import math
from pathlib import Path

from flatten_core import _decode_float_list, flatten_lightcurve_core


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    dataset_path = repo_root / ".cache/astro-benchmark/datasets/tess-curve-4096.json"
    with dataset_path.open(encoding="utf-8") as fh:
        data = json.load(fh)

    time_arr = _decode_float_list(data["time"])
    flux_arr = _decode_float_list(data["flux"])
    flux_err_arr = _decode_float_list(data["fluxError"])

    total = 0.0
    for window_length in (101, 301):
        for _ in range(4):
            out_flux, out_err, trend = flatten_lightcurve_core(
                time_arr,
                flux_arr,
                flux_err_arr,
                window_length,
                2,
                5,
                3,
                3.0,
            )
            total += sum(v for v in out_flux if math.isfinite(v))
            total += sum(v for v in out_err if math.isfinite(v))
            total += sum(v for v in trend if math.isfinite(v))

    print(f"flatten workload ok: checksum={total:.6f}")


if __name__ == "__main__":
    main()
