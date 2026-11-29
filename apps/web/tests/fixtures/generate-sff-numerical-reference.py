"""Generate strict SFF primitive fixtures using the installed upstream runtime.

Run with apps/api/.venv/bin/python from the repository root. These fixtures test
each stage independently, rather than allowing final flux tolerances to mask an
incorrect normalizer, spline basis, or arclength calculation.
"""

import json
from pathlib import Path

import numpy as np
from lightkurve.correctors.designmatrix import create_spline_matrix, create_sparse_spline_matrix
from lightkurve.correctors.sffcorrector import _estimate_arclength


def main():
    rng = np.random.default_rng(318)
    x = np.sort(rng.uniform(-0.1, 0.6, 33))
    col = np.array([3.001, 3.003, 3.015, 3.0011, 3.032])
    row = np.array([1.1, 1.11, 1.125, 1.09, 1.14])
    fixtures = {"statistics": [], "splines": [],
                "arclength": {"col": col.tolist(), "row": row.tolist(),
                              "value": _estimate_arclength(col, row).tolist()}}
    for dtype in [np.float32, np.float64]:
        for count in [7, 65, 257]:
            values = (rng.normal(size=count) * 0.0004 + 1.0001).astype(dtype)
            fixtures["statistics"].append({"storage": np.dtype(dtype).name,
                "values": values.tolist(), "mean": float(values.mean()),
                "std": float(values.std()), "median": float(np.median(values))})
    for degree in [1, 2, 3]:
        for sparse in [False, True]:
            create = create_sparse_spline_matrix if sparse else create_spline_matrix
            dm = create(x, n_knots=8, degree=degree)
            matrix = dm.X.toarray() if sparse else dm.X
            fixtures["splines"].append({"x": x.tolist(), "degree": degree,
                "nKnots": 8, "sparse": sparse, "columns": matrix.T.tolist()})
    Path(__file__).with_name("sff-numerical-reference.json").write_text(
        json.dumps(fixtures, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
