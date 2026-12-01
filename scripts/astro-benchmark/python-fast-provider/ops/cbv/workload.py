"""Representative workload for fast-anything scan/port/bench on correctors.cbv."""

from __future__ import annotations

import json
import math
from pathlib import Path

from cbv_core import _decode_float_list, _decode_int_list, cbv_gaussian_prior_core


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    dataset_path = repo_root / ".cache/astro-benchmark/datasets/kepler-cbv-469.json"
    with dataset_path.open(encoding="utf-8") as fh:
        data = json.load(fh)

    time_arr = _decode_float_list(data["time"])
    flux_arr = _decode_float_list(data["flux"])
    flux_err_arr = _decode_float_list(data["fluxError"])
    cadenceno_arr = _decode_int_list(data["cadenceno"])

    cbv_set = data["cbvs"][0]
    cbv_cadenceno_arr = _decode_int_list(cbv_set["cadenceno"])
    num_vectors = 8
    cbv_vectors_flat: list[float] = []
    for idx in range(1, num_vectors + 1):
        cbv_vectors_flat.extend(_decode_float_list(cbv_set["vectors"][str(idx)]))

    total = 0.0
    for alpha in (1e-4, 1e-2):
        for _ in range(15):
            out_flux, out_err = cbv_gaussian_prior_core(
                time_arr,
                flux_arr,
                flux_err_arr,
                cadenceno_arr,
                cbv_cadenceno_arr,
                cbv_vectors_flat,
                num_vectors,
                alpha,
                5.0,
                5,
            )
            total += sum(v for v in out_flux if math.isfinite(v))
            total += sum(v for v in out_err if math.isfinite(v))

    print(f"cbv workload ok: checksum={total:.3f}")


if __name__ == "__main__":
    main()
