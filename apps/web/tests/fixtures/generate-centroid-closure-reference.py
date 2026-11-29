"""Independent native quadratic-centroid fixtures for fixed-size GEMV rounding.

No downloads. Uses Lightkurve's installed reference implementation, pinned by its
source checksum and by the port's upstream revision below.
https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/utils.py
"""

import hashlib
import inspect
import json
import warnings
from pathlib import Path

import lightkurve as lk
import numpy as np


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {key: clean(v) for key, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else "NaN"
    return value


def main():
    rng = np.random.default_rng(0xC3117)
    cases = []
    for group in ["float64-signed", "float32-positive", "float64-near-flat",
                  "float32-masked", "float64-masked"]:
        for i in range(32):
            storage = "float32" if group.startswith("float32") else "float64"
            values = rng.uniform(-1e5, 1e5, 9)
            if group == "float32-positive":
                values = rng.uniform(0, 1e7, 9)
            if group == "float64-near-flat":
                values = 1e9 + rng.normal(0, 1e-3, 9)
            values = values.astype(storage).reshape(3, 3)
            mask = None
            if group.endswith("masked"):
                mask = np.zeros((3, 3), dtype=bool)
                mask.flat[[4, 5] if i % 2 else [1, 3, 4, 5]] = True
            expected = lk.utils.centroid_quadratic(values, mask=mask)
            cases.append({"name": f"{group}-{i}", "storage": storage,
                          "values": values.ravel(),
                          "mask": None if mask is None else mask.ravel(),
                          "expected": expected})
    source = Path(inspect.getfile(lk.utils))
    output = {"upstreamRevision": "f762d52b09f0e928b691e4a5700dcb849fcbcb27",
              "lightkurve": lk.__version__, "numpy": np.__version__,
              "nativeSourceSha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "seed": 0xC3117, "cases": cases}
    path = Path(__file__).with_name("centroid-closure-reference.json")
    path.write_text(json.dumps(clean(output), separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Wrote {len(cases)} independent native centroid cases: {path}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
