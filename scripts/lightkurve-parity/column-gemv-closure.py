"""Capture independent native F GEMV fixtures without astronomy searches/downloads.

The large cache is reusable; this script regenerates it only when its seed,
generator, NumPy version, or native machine identity changes. Compact regression
fixtures retain one row and the original matrix shape because F GEMV dispatch
uses the shape while every output row is arithmetically independent.
"""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from reference import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/lightkurve-column-gemv-closure.json")
    args = parser.parse_args()
    directory = ROOT / ".cache/lightkurve-parity/column-gemv-closure"
    directory.mkdir(exist_ok=True)
    metadata = {"seed": 0x46474D56434C, "numpy": np.__version__,
                "numpyGitRevision": np.version.git_revision,
                "blas": np.__config__.CONFIG.get("Build Dependencies", {}).get("blas", {}),
                "machine": platform.machine(),
                "platform": platform.platform(),
                "generatorSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    reference = directory / "native.json"
    if not reference.exists() or json.loads(reference.read_text()).get("metadata") != metadata:
        rng = np.random.default_rng(metadata["seed"])
        shapes = [(2, 3), (3, 4), (6, 9), (7, 257), (7, 513),
                  (8, 127), (8, 128), (9, 113), (9, 114), (16, 63), (16, 64),
                  (31, 33), (31, 34), (32, 31), (32, 32), (64, 15), (64, 16),
                  (127, 8), (128, 8), (257, 4), (300, 9), (384, 14), (513, 13),
                  *[(m, n) for m in [473, 512] for n in [3, 13, 14, 23, 31, 32, 33, 75, 166, 512]]]
        cases, fixtures = [], []
        for group in ["normal", "positive", "cancellation", "binary-scaled"]:
            for index, (rows, width) in enumerate(shapes):
                matrix = rng.normal(size=(rows, width))
                weights = rng.normal(size=width)
                if group == "positive":
                    matrix = np.abs(matrix) * 1e7
                    weights = np.abs(weights) * 1e-3
                elif group == "cancellation":
                    matrix = 1e8 + matrix * 1e-5
                    weights = np.tile([1., -1.], (width + 1)//2)[:width] + weights*1e-12
                elif group == "binary-scaled":
                    matrix = np.ldexp(matrix, rng.integers(-350, 351, size=(rows, 1)))
                    weights = np.ldexp(weights, rng.integers(-100, 101, size=width))
                matrix = np.array(matrix, order="F")
                expected = matrix.dot(weights)
                case = {"id": f"{group}-{rows}x{width}", "group": group, "shape": [rows, width],
                        "columns": matrix.T, "coefficients": weights, "expected": expected}
                cases.append(case)
                # Keep full-shape dispatch while storing one independent row.
                row = (index * 19 + 3) % rows
                fixtures.append({"id": case["id"], "shape": case["shape"], "row": row,
                                 "values": matrix[row], "coefficients": weights,
                                 "expected": expected[row]})
        for rows in [2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 31, 32, 63, 64,
                     127, 128, 255, 256, 257, 300, 384, 511, 513, 1024]:
            widths = {1, 2, 3, 4, 7, 9, 13, 14, 23, 31, 32, 33, 63, 64, 65,
                      75, 129, 257, 513, 1025, max(1, 1024//rows-1),
                      max(1, 1024//rows), 1024//rows+1}
            for width in sorted(widths):
                matrix = rng.normal(size=(rows, width))
                weights = rng.normal(size=width)
                cases.append({"id": f"boundary-normal-{rows}x{width}",
                              "group": "boundary-normal", "shape": [rows, width],
                              "columns": matrix.T, "coefficients": weights,
                              "expected": np.array(matrix, order="F").dot(weights)})
        write_json(reference, {"metadata": metadata, "cases": cases})
        write_json(ROOT / "apps/web/tests/fixtures/column-gemv-closure-reference.json",
                   {"metadata": metadata, "cases": fixtures})
        print(f"Captured {len(cases)} independent matrix products")
    if not args.capture_only:
        subprocess.run(["bun", str(Path(__file__).with_suffix(".ts")),
                        "--native-reference", str(reference), "--output", str(args.output)],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
