"""Regenerate the small fbpca/float32-regression stage reference without downloads.

Run with apps/api/.venv/bin/python from the repository root. The end-to-end
parity runner uses independent real FITS inputs; this only checks stage contracts.
"""

import importlib.metadata
import inspect
import hashlib
import json
from pathlib import Path

import fbpca
import numpy as np


def main():
    rng = np.random.RandomState(31)
    matrix = rng.normal(size=(40, 28))
    cases = []
    for name, array in [("tall", matrix), ("wide", matrix.T.copy())]:
        np.random.seed(42)
        vectors, _, _ = fbpca.pca(array, 3, n_iter=10)
        cases.append({"name": name, "input": array.tolist(),
                      "center": (array.sum(axis=0) / len(array)).tolist(),
                      "vectors": vectors.tolist()})
    flux = np.array([12345.1, 12349.2, 12342.05, 12344.7, 12347.3, 12341.9], dtype=np.float32)
    errors = np.array([0.31, 0.52, 0.29, 0.44, 0.61, 0.47], dtype=np.float32)
    design = np.array([[1, .1], [1, -.4], [1, .6], [1, -.9], [1, .2], [1, .5]])
    priors = np.array([1000., 1000.])
    precision = design.T.dot(design / errors[:, None] ** 2) + np.diag(1 / priors ** 2)
    target = design.T.dot(flux / errors ** 2)
    result = {"upstream": "fbpca 1.0 / Lightkurve 2.6.0", "seed": 42,
              "packages": {name: importlib.metadata.version(name) for name in
                           ["fbpca", "numpy", "scipy", "lightkurve"]},
              "fbpcaSourceSha256": hashlib.sha256(Path(inspect.getfile(fbpca)).read_bytes()).hexdigest(),
              "cases": cases, "regression": {"flux": flux.tolist(), "errors": errors.tolist(),
              "columns": design.T.tolist(), "priors": priors.tolist(),
              "precision": precision.tolist(),
              "coefficients": np.linalg.solve(precision, target).tolist()}}
    Path(__file__).with_name("pld-pca-stage-reference.json").write_text(
        json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
