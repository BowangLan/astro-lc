"""Independent native solve vectors; matrices regenerate from exact binary LCG inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
MANIFEST = ROOT / ".cache/lightkurve-parity/lu-all-actual/manifest.json"


def inputs(n, family):
    state = (0xD6151D02 ^ n ^ (0x9E3779B9 if family == "signed" else 0)) & 0xffffffff
    seed = state
    def next_value():
        nonlocal state
        state = (1664525*state+1013904223) & 0xffffffff
        return state / 4294967296. - .5
    a = np.empty((n, n))
    for row in range(n):
        for col in range(n):
            a[row, col] = next_value() + (n if family == "diagonal" and row == col else 0.)
    b = np.array([next_value() for _ in range(n)])
    return seed, a, b


def main():
    manifest = json.loads(MANIFEST.read_text())
    sizes = sorted({row["n"] for row in manifest["systems"]} | {12, 13, 63, 64, 128, 129})
    cases = []
    for family in ("diagonal", "signed"):
        for n in sizes:
            seed, a, b = inputs(n, family)
            expected = np.linalg.solve(a, b)
            cases.append({"family": family, "n": n, "seed": seed,
                          "inputSha256": hashlib.sha256(a.astype("<f8").tobytes()+b.astype("<f8").tobytes()).hexdigest(),
                          "expected": expected.tolist()})
    output = {"metadata": {"numpy": np.__version__, "numpyRevision": np.version.git_revision,
                           "blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"],
                           "generatorSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           "inputDefinition": "U32 LCG with exact binary-fraction entries; diagonal adds n only at A[i,i]."},
              "cases": cases}
    path = Path(__file__).with_name("lapack-solve-reference.json")
    path.write_text(json.dumps(output, indent=2)+"\n")
    print(f"Saved {len(cases)} independent native solve vectors for {len(sizes)} sizes")


if __name__ == "__main__":
    main()
