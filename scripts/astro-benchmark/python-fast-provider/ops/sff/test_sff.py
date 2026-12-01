"""SFF functional tests; real-data oracle checks use the existing offline cache.

Run with the locked apps/api Python and one numerical thread (see SFF-VALIDATION.md).
No performance measurement is performed here.
"""
from __future__ import annotations
import copy
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import unittest

import sff_core

ROOT = Path(__file__).resolve().parents[5]
DATASET = ROOT / ".cache/astro-benchmark/datasets/k2-pixels-512.json"

class SffTests(unittest.TestCase):
    def test_acceleration_is_enabled(self):
        self.assertEqual(sff_core.sff_correct_core.__module__, "fa_sff_core_sff_correct_core")

    def test_input_validation(self):
        args = [[float(i) for i in range(16)], [100.0] * 16, [1.0] * 16,
                False, False, [0.1 * i for i in range(16)], [0.2 * i for i in range(16)],
                1, 5, 1.5, False, 42]
        for index, invalid in ((0, []), (1, []), (2, [0.0] * 16), (5, []),
                               (7, 0), (7, 100001), (8, 2049), (9, math.nan),
                               (9, 1e-300)):
            with self.subTest(index=index, invalid=str(invalid)[:20]):
                bad = args.copy()
                bad[index] = invalid
                with self.assertRaises(ValueError):
                    sff_core.sff_correct_core(*bad)
        bad = args.copy()
        bad[5] = [1.0] * 16
        bad[6] = [2.0] * 16
        with self.assertRaisesRegex(ValueError, "no centroid motion"):
            sff_core.sff_correct_core(*bad)

    @unittest.skipUnless(DATASET.exists(), "requires prepared K2 benchmark data")
    def test_exact_lightkurve_parity(self):
        sys.path.insert(0, str(ROOT / "scripts/astro-benchmark"))
        spec = importlib.util.spec_from_file_location("sff_lightkurve_reference", ROOT / "scripts/astro-benchmark/lightkurve-provider.py")
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        data = json.loads(DATASET.read_text())
        for dtype in ("float32", "float64"):
            for restore in (False, True):
                with self.subTest(dtype=dtype, restore_trend=restore):
                    current = copy.deepcopy(data)
                    # Promote represented float32 values rather than reinterpreting raw decimals.
                    for field in ("flux", "fluxError"):
                        values, _ = sff_core._decode_float_list(current[field])
                        current[field] = {"dtype": dtype, "values": values}
                    options = {"windows": 20, "bins": 5, "timescale": 1.5, "restore_trend": restore}
                    case = {"operation": "correctors.sff", "options": options}
                    oracle, _ = reference.prepare_callable(current, case)
                    expected = reference.canonical_output("correctors.sff", oracle())["fields"]
                    actual = sff_core.prepare_benchmark_callable(current, options)()
                    for field in ("flux", "fluxError"):
                        self.assertEqual(len(actual[field]), len(expected[field]))
                        for index, (a, b) in enumerate(zip(actual[field], expected[field])):
                            self.assertEqual(struct.pack("=d", a), struct.pack("=d", b),
                                             f"validationOutput.fields.{field}[{index}]: {a} != {b}")

if __name__ == "__main__":
    unittest.main()
