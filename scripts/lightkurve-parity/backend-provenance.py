"""Record the installed numerical backends used by controlled parity probes."""

import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
import numpy.linalg._umath_linalg as numpy_linalg
import scipy.linalg._flapack as scipy_lapack

ROOT = Path(__file__).resolve().parents[2]


def native_linkage(module):
    if platform.system() != "Darwin":
        return {"available": False, "reason": "Mach-O linkage inspection requires macOS"}
    path = Path(module.__file__)
    symbols = subprocess.run(["nm", "-u", str(path)], capture_output=True, text=True, check=True).stdout
    libraries = subprocess.run(["otool", "-L", str(path)], capture_output=True, text=True, check=True).stdout
    return {"module": path.name,
            "lapackSymbols": [line.strip() for line in symbols.splitlines()
                              if any(name in line for name in ["gesv", "gesdd", "gesvd"])],
            "linkedLibraries": [line.strip() for line in libraries.splitlines()[1:]]}

matrix = ROOT / "node_modules/ml-matrix/package.json"
if not matrix.exists():
    matrix = ROOT / "apps/web/node_modules/ml-matrix/package.json"
output = {
    "platform": platform.platform(),
    "numpyVersion": np.__version__,
    "numpyBuildDependencies": np.show_config(mode="dicts")["Build Dependencies"],
    "scipyVersion": scipy.__version__,
    "scipyBuildDependencies": scipy.show_config(mode="dicts")["Build Dependencies"],
    "fbpcaVersion": importlib.metadata.version("fbpca"),
    "mlMatrixVersion": json.loads(matrix.read_text())["version"],
    "nativeLinkage": {"numpyLinalg": native_linkage(numpy_linalg),
                      "scipyLapack": native_linkage(scipy_lapack)},
    "primaryReferences": {
        "numpySolve": "https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html",
        "scipySvd": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html",
        "accelerateLapackAbi": "https://developer.apple.com/documentation/accelerate/cblas_side",
    },
}
print(json.dumps(output, indent=2))
