"""Generate deterministic binary64 FMA cases with the platform libc oracle.

No third-party Python packages, downloads, or archive data are used. Arguments
and expected results are serialized as exact IEEE-754 hexadecimal bit patterns;
NaN payloads are deliberately excluded from the comparison contract. The large
case file defaults to the ignored parity cache and must not be checked in.
"""

import argparse
import ctypes
import hashlib
import json
import math
import platform
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED = 0x534150464D41


def bits(value):
    return struct.pack(">d", value).hex()


def number(raw):
    return struct.unpack(">d", raw.to_bytes(8, "big"))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".cache/lightkurve-parity/fma-validation/cases.json")
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=DEFAULT_SEED)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    native = ctypes.CDLL(None)
    fma = native.fma
    fma.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    fma.restype = ctypes.c_double
    native.fegetround.restype = ctypes.c_int
    rounding_mode = native.fegetround()
    if rounding_mode != 0:
        raise RuntimeError("This probe requires the platform's default nearest-even rounding mode")

    rows = []

    def finite():
        while True:
            raw = rng.getrandbits(64)
            if (raw >> 52) & 2047 != 2047:
                return number(raw)

    def add(category, a, b, c):
        expected = fma(a, b, c)
        rows.append([category, bits(a), bits(b), bits(c),
                     "NaN" if math.isnan(expected) else bits(expected)])

    for _ in range(50_000):
        add("random-finite-bits", finite(), finite(), finite())

    for _ in range(20_000):
        values = [math.ldexp(rng.uniform(-1e8, 1e8), rng.randrange(-50, 51)) for _ in range(3)]
        add("scientific-range", *values)

    for _ in range(20_000):
        a = math.ldexp(rng.uniform(-2, 2), rng.randrange(-900, 901))
        b = math.ldexp(rng.uniform(-2, 2), rng.randrange(-900, 901))
        product = a * b
        if math.isfinite(product):
            add("rounded-product-cancellation", a, b, -product)

    for _ in range(20_000):
        a = number((rng.getrandbits(1) << 63) | rng.getrandbits(52))
        c = number((rng.getrandbits(1) << 63) | rng.getrandbits(53))
        b = math.ldexp(rng.uniform(-2, 2), rng.randrange(-100, 101))
        add("subnormal", a, b, c)

    for _ in range(10_000):
        a = number((rng.getrandbits(1) << 63) | (rng.randrange(2023, 2047) << 52)
                   | rng.getrandbits(52))
        b = rng.choice([1.0, 1.0000000000000002, 2.0, 4.0, 0.5,
                        math.ldexp(rng.uniform(1, 2), rng.randrange(1, 54))])
        c = -math.copysign(number((2046 << 52) | rng.getrandbits(52)), a)
        add("overflow-cancellation", a, b, c)

    for exponent in range(-1074, 1024, 7):
        a = math.ldexp(1, exponent)
        for sign in [-1, 1]:
            for b in [0.5, 1 - 2**-53, 1 + 2**-52]:
                add("powers-and-halfway", sign * a, b, -sign * a)

    values = [0.0, -0.0, 1.0, -1.0, math.ulp(0.0), -math.ulp(0.0)]
    for a in values:
        for b in values:
            for c in values:
                add("signed-zero-and-underflow", a, b, c)

    values = [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan]
    for a in values:
        for b in values:
            for c in values:
                add("nonfinite", a, b, c)

    case_json = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    metadata = {
        "native": "ctypes.CDLL(None).fma",
        "nativeRoundingMode": rounding_mode,
        "seed": hex(args.seed),
        "python": sys.version,
        "platform": platform.platform(),
        "generatorSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "casesSha256": hashlib.sha256(case_json.encode()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schemaVersion": 1, "metadata": metadata, "cases": rows},
                                     separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Generated {len(rows)} native FMA cases: {args.output}")


if __name__ == "__main__":
    main()
