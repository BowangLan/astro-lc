"""Independent generic C/F and CSR native dot fixtures for kernel inference."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from reference import ROOT, write_json

directory = ROOT / ".cache/lightkurve-parity/pca-closure-dot-random"
directory.mkdir(exist_ok=True)
rng = np.random.default_rng(0x504341444f54)
files = []
for rows in [1, 2, 4, 8, 16, 32, 64, 128, 166, 212, 473, 512]:
    for columns in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 20, 23, 32, 43, 59, 75, 80, 128, 166, 212, 473, 512]:
        matrix = rng.normal(size=(rows, columns))
        weights = rng.normal(size=columns)
        for layout in ["C", "F", "csr"]:
            array = np.array(matrix, order=layout) if layout != "csr" else csr_matrix(np.where(rng.random(matrix.shape) > .35, matrix, 0))
            payload = {"id": f"random-{layout}-{rows}x{columns}", "name": "generic", "layout": layout,
                       "columns": matrix.T if layout != "csr" else array.toarray().T,
                       "coefficients": weights, "shape": matrix.shape,
                       "expected": array.dot(weights)}
            if layout == "csr":
                payload.update(csrIndices=array.indices, csrIndptr=array.indptr)
            path = directory / f"{payload['id']}.json"
            write_json(path, payload)
            files.append(str(path))
write_json(directory / "manifest.json", files)
print(f"Captured {len(files)} native products")
