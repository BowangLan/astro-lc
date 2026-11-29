"""Independent contiguous native DDOT controls for packed triangular solve tails."""
import ctypes
import ctypes.util
import hashlib
from pathlib import Path

import numpy as np

from reference import ROOT, write_json


def main():
    library = ctypes.CDLL(ctypes.util.find_library("Accelerate"))
    P = ctypes.POINTER(ctypes.c_double)
    dot = library.cblas_ddot
    dot.argtypes = [ctypes.c_int, P, ctypes.c_int, P, ctypes.c_int]
    dot.restype = ctypes.c_double
    rng = np.random.default_rng(0x44444F545041434B)
    cases = []
    for width in (64, 128):
        for kind in ("normal", "positive", "cancellation", "scaled"):
            for trial in range(128):
                a, b = rng.normal(size=(2, width))
                if kind == "positive":
                    a, b = np.abs(a), np.abs(b)
                elif kind == "cancellation":
                    a = 1e8 + a * 1e-5
                    b = np.tile([1., -1.], width//2) + b * 1e-12
                elif kind == "scaled":
                    a = np.ldexp(a, rng.integers(-200, 201, size=width))
                    b = np.ldexp(b, rng.integers(-200, 201, size=width))
                expected = dot(width, a.ctypes.data_as(P), 1, b.ctypes.data_as(P), 1)
                cases.append({"id": f"{kind}:{width}:{trial}", "a": a, "b": b,
                              "expected": expected})
    write_json(ROOT / ".cache/lightkurve-parity/contiguous-dot-native.json",
               {"generatorSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "numpy": np.__version__, "cases": cases})
    print(f"Captured {len(cases)} independent contiguous DDOT values")


if __name__ == "__main__":
    main()
