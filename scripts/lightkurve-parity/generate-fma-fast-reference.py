"""Independent libc-FMA stress corpus for the bounded error-free fast path.

Writes ignored binary input (little-endian rows of a,b,c,expected) plus metadata.
One third of the cases cancel the rounded product, another third perturb that
cancellation at half/integer source ULPs. No network or archive data is used.
"""

import argparse
import ctypes
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=ROOT / ".cache/lightkurve-parity/fma-fast-native.bin")
parser.add_argument("--count", type=int, default=1_000_000)
parser.add_argument("--seed", type=int, default=765913)
args = parser.parse_args()
if args.count < 3:
    parser.error("--count must be at least three")
rng = np.random.default_rng(args.seed)
count = args.count
a = np.ldexp(rng.uniform(1, 2, count) * rng.choice([-1, 1], count), rng.integers(-449, 450, count))
b = np.ldexp(rng.uniform(1, 2, count) * rng.choice([-1, 1], count), rng.integers(-449, 450, count))
c = np.ldexp(rng.uniform(1, 2, count) * rng.choice([-1, 1], count), rng.integers(-900, 900, count))
product = a * b
third = count // 3
c[:third] = -product[:third]
c[third:2 * third] = (-product[third:2 * third] + np.spacing(product[third:2 * third])
                      * rng.choice([-.5, .5, -1, 1, -2, 2], third))
native = ctypes.CDLL(None)
native.fma.argtypes = [ctypes.c_double] * 3
native.fma.restype = ctypes.c_double
native.fegetround.restype = ctypes.c_int
if native.fegetround() != 0:
    raise RuntimeError("Native probe requires round-to-nearest, ties-to-even")
expected = np.fromiter((native.fma(x, y, z) for x, y, z in zip(a, b, c)),
                       dtype=np.float64, count=count)
rows = np.column_stack([a, b, c, expected]).astype("<f8")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_bytes(rows.tobytes())
metadata = {"schemaVersion": 1, "format": "float64-le-a-b-c-expected", "count": count,
            "seed": args.seed, "native": "ctypes.CDLL(None).fma", "platform": platform.platform(),
            "python": sys.version, "numpy": np.__version__,
            "groups": {"roundedProductCancellation": third,
                       "halfUlpCancellation": third, "normalRange": count - 2 * third},
            "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            "generatorSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
Path(str(args.output) + ".json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps({"count": count, "output": str(args.output), "sha256": metadata["sha256"]}))
