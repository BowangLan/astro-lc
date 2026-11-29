"""Validate the fixed-size quadratic GEMV kernel independently and on real inputs.

References use native NumPy matrix-vector products; no source arrays or final
coordinates are rounded or adjusted. Native astronomy inputs are reused from
the existing cache. Large synthetic arrays remain ignored cache artifacts.
"""

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
import warnings
from pathlib import Path

import lightkurve as lk
import numpy as np

from reference import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/lightkurve-centroid-closure.json")
    args = parser.parse_args()
    directory = args.cache / "centroid-closure"
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"seed": 81393891, "numpy": np.__version__, "lightkurve": lk.__version__,
                "nativeUtilsSha256": hashlib.sha256(Path(inspect.getfile(lk.utils)).read_bytes()).hexdigest(),
                "generatorSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    reference = directory / "large-native.json"
    if not reference.exists() or json.loads(reference.read_text()).get("metadata") != metadata:
        rng = np.random.default_rng(metadata["seed"])
        design = np.array([[1, x, y, x*x, x*y, y*y]
                           for y in [-1, 0, 1] for x in [-1, 0, 1]])
        inverse = np.linalg.inv(design.T @ design) @ design.T
        groups = {
            "float64-signed": rng.uniform(-1e8, 1e8, (2000, 9)),
            "float32-positive": rng.uniform(0, 1e7, (2000, 9)).astype(np.float32),
            "float64-cancellation": 1e9 + rng.normal(0, 1e-3, (2000, 9)),
            "float32-cancellation": (1e6 + rng.normal(0, .2, (2000, 9))).astype(np.float32),
            "binary-scaled": np.ldexp(rng.uniform(-2, 2, (2000, 9)),
                                      rng.integers(-500, 501, (2000, 1))),
        }
        cases = []
        for group, values in groups.items():
            for index, patch in enumerate(values):
                # Match the native estimator's vector flatten allocation and dtype.
                coefficients = inverse @ patch.flatten()
                _, b, c, d, e, f = coefficients
                determinant = 4*d*f - e**2
                coordinates = [np.nan, np.nan] if abs(determinant) < 1e-6 else [
                    1 - (2*f*b - c*e) / determinant,
                    1 - (2*d*c - b*e) / determinant,
                ]
                if index < 64:
                    direct = lk.utils.centroid_quadratic(patch.reshape(3, 3))
                    assert np.array_equal(coordinates, direct, equal_nan=True)
                cases.append({"group": group, "storage": values.dtype.name,
                              "values": patch, "coefficients": coefficients,
                              "coordinates": coordinates, "nativeSquare": e**2,
                              "nativeDeterminant": determinant})
        write_json(reference, {"metadata": metadata, "matrix": inverse, "cases": cases})
    subprocess.run([sys.executable, str(Path(__file__).with_name("sap-centroid-evidence.py")),
                    "--cache", str(args.cache.resolve()), "--export-only"], cwd=ROOT, check=True)
    subprocess.run(["bun", str(Path(__file__).with_suffix(".ts")), "--cache", str(args.cache.resolve()),
                    "--native-reference", str(reference.resolve()), "--output", str(args.output.resolve())],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
