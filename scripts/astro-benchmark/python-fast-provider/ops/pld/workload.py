"""Representative workload for fast-anything scan/port/bench on correctors.pld."""

from __future__ import annotations

import json
import math
from pathlib import Path

from pld_core import _decode_float_list, pld_extract_core


def _load_case(dataset_path: Path) -> tuple[list[float], list[float], list[float], bool, bool, int, int, list[int], list[bool], str]:
    with dataset_path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    frames = data["pixelFrames"]
    time_arr, _ = _decode_float_list(data["time"])
    pixel_values, values_is_f32 = _decode_float_list(frames["values"])
    pixel_errors, errors_is_f32 = _decode_float_list(frames["errors"])
    width = int(frames["width"])
    height = int(frames["height"])
    cadence_rows = [int(v) for v in frames["cadenceRows"]["values"]]
    raw_mask = frames.get("pipelineMask")
    pipeline_mask = [bool(v) for v in raw_mask] if raw_mask is not None else []
    mission = str(data.get("mission") or "")
    return (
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
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    datasets_dir = repo_root / ".cache/astro-benchmark/datasets"

    kepler = _load_case(datasets_dir / "kepler-pixels-473.json")
    k2 = _load_case(datasets_dir / "k2-pixels-512.json")

    total = 0.0
    f1, e1 = pld_extract_core(*kepler, 0, 0, 42)
    total += sum(v for v in f1 if math.isfinite(v))
    total += sum(v for v in e1 if math.isfinite(v))

    f2, e2 = pld_extract_core(*k2, 1, 4, 42)
    total += sum(v for v in f2 if math.isfinite(v))
    total += sum(v for v in e2 if math.isfinite(v))

    print(f"pld workload ok: checksum={total:.6f}")


if __name__ == "__main__":
    main()
