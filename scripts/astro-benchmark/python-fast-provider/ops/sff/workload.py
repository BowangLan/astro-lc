"""Representative workload for fast-anything scan/port/bench on correctors.sff."""

from __future__ import annotations

import json
import math
from pathlib import Path

from sff_core import _decode_float_list, sff_correct_core


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    dataset_path = repo_root / ".cache/astro-benchmark/datasets/k2-pixels-512.json"
    with dataset_path.open(encoding="utf-8") as fh:
        data = json.load(fh)

    time_arr, _ = _decode_float_list(data["time"])
    flux_arr, flux_is_f32 = _decode_float_list(data["flux"])
    flux_err_arr, flux_err_is_f32 = _decode_float_list(data["fluxError"])
    centroid_col, _ = _decode_float_list(data["centroidCol"])
    centroid_row, _ = _decode_float_list(data["centroidRow"])

    total = 0.0
    for restore_trend in (False, True):
        out_flux, out_err = sff_correct_core(
            time_arr,
            flux_arr,
            flux_err_arr,
            flux_is_f32,
            flux_err_is_f32,
            centroid_col,
            centroid_row,
            20,
            5,
            1.5,
            restore_trend,
            42,
        )
        total += sum(v for v in out_flux if math.isfinite(v))
        total += sum(v for v in out_err if math.isfinite(v))

    print(f"sff workload ok: checksum={total:.6f}")


if __name__ == "__main__":
    main()
