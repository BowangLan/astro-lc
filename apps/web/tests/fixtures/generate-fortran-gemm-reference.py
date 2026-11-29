"""Independent positive-alpha/zero-beta Fortran-output DGEMM bit fixtures.

Inputs regenerate from an integer LCG using exact binary fractions. No cached
astronomical arrays or application numerical helpers are used by this oracle.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg.blas import dgemm


def main():
    shapes = {
        (18, 18, 60), (18, 18, 37), (512, 16, 16), (18, 18, 136),
        (512, 18, 18), (512, 3, 3), (512, 4, 4), (5, 5, 29),
        (473, 3, 3), (473, 6, 6), (5, 5, 12), (5, 5, 60),
        (399, 4, 4), (400, 4, 4), (4, 4, 399), (4, 4, 400),
        (130, 7, 7), (131, 7, 7), (7, 7, 130), (7, 7, 131),
        (5, 2, 2), (513, 3, 3),
    }
    cases = []
    for family in ("signed", "positive", "scaled"):
        for rows, inner, width in sorted(shapes):
            seed = (0xA15FB27D ^ rows ^ (inner << 12) ^ (width << 20)) & 0xffffffff
            state = seed

            def value():
                nonlocal state
                state = (1664525 * state + 1013904223) & 0xffffffff
                result = state / 4294967296. - .5
                if family == "positive":
                    result = abs(result)
                elif family == "scaled":
                    result *= 2. ** (state % 49 - 24)
                return result

            left = np.array([[value() for _ in range(inner)] for _ in range(rows)])
            right = np.array([[value() for _ in range(width)] for _ in range(inner)])
            expected = dgemm(alpha=1., a=np.array(left, order="F"),
                             b=np.array(right, order="F"), beta=0.)
            cases.append({"shape": [rows, inner, width], "family": family, "seed": seed,
                          "inputSha256": hashlib.sha256(left.astype("<f8").tobytes()
                                                        + right.astype("<f8").tobytes()).hexdigest(),
                          "expectedSha256": hashlib.sha256(expected.astype("<f8").tobytes()).hexdigest()})
    delta = 2. ** -27
    left = np.tile([-1., 1. + delta], (5, 1))
    right = np.array([[1., 1.], [1. - delta, 1. - delta]])
    output = {
        "metadata": {"numpy": np.__version__, "scipy": scipy.__version__,
                     "numpyRevision": np.version.git_revision,
                     "generatorSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "nativeCall": "scipy.linalg.blas.dgemm(alpha=1,a=FortranA,b=FortranB,beta=0)",
                     "encoding": "SHA256 of row-major little-endian binary64 output; exact bits, no tolerance",
                     "inputDefinition": "U32 LCG 1664525*x+1013904223; signed x/2^32-.5; positive abs; scaled times 2^(x%49-24)."},
        "cancellation": {"left": left.tolist(), "right": right.tolist(),
                         "expected": dgemm(alpha=1., a=left, b=right, beta=0.).tolist()},
        "cases": cases,
    }
    path = Path(__file__).with_name("fortran-gemm-reference.json")
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Saved {len(cases)} independent Fortran DGEMM bit fixtures")


if __name__ == "__main__":
    main()
