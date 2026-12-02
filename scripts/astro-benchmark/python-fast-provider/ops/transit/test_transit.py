"""Compiled workflow regression tests; build_native.py --operation transit first."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import transit_core

BENCHMARK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BENCHMARK))
from benchmark_cases import PI_MENSAE_OPTIONS, PI_MENSAE_VALIDATION
from benchmark_validation import REQUIRED_FIELDS, compare_fields_with_policy
from pi_mensae_dataset import prepare_pi_mensae_dataset


def load_provider(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TransitKernelTests(unittest.TestCase):
    def assert_nested_equal(self, actual, expected):
        if isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                self.assert_nested_equal(actual[key], expected[key])
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_nested_equal(left, right)
        elif isinstance(expected, float) and math.isnan(expected):
            self.assertTrue(math.isnan(actual))
        else:
            self.assertEqual(actual, expected)

    def test_compiled_helpers_keep_inclusive_masks_iterative_clipping_and_lineage(self):
        self.assertTrue(transit_core.transit_from_flattened_core.__module__.startswith("fa_bin_"))
        self.assertTrue(transit_core.flatten_core.flatten_lightcurve_core.__module__.startswith("fa_flatten_"))
        values = [1.0] * 100 + [1.1, 10.0, math.nan, math.inf]
        args = ([float(i) for i in range(len(values))], values, [0.1] * len(values), list(range(1000, 1104)), [[1., 2.]], 6., 10., 0., 0.1)
        actual = transit_core.transit_from_flattened_core(*args)
        self.assert_nested_equal(actual, transit_core.python_transit_from_flattened_core(*args))
        self.assertEqual(len(actual["masked"]["flux"]), 102)
        self.assertEqual(len(actual["clipped"]["flux"]), 98)
        # Astropy can omit cadences beyond its reconstructed final floating
        # boundary. Validate actual native grouping rather than assume every
        # folded cadence belongs to a bin.
        import astropy.units as u
        from astropy.time import TimeDelta
        import lightkurve as lk
        import numpy as np
        from transit_reference import native_bin_columns
        folded = actual["folded"]
        reference = lk.LightCurve(time=TimeDelta(folded["time"], format="jd"),
                                  flux=folded["flux"], flux_err=folded["fluxError"])
        reference["source_index"] = folded["sourceIndices"]
        binned = reference.bin(time_bin_size=.1 * u.day)
        expected_bins = native_bin_columns(reference, binned)
        for key in ("counts", "memberOffsets", "memberSourceIndices"):
            np.testing.assert_array_equal(actual["binned"][key], expected_bins[key])
        self.assertEqual(sum(actual["binned"]["counts"]), len(expected_bins["memberSourceIndices"]))
        for original, source in zip(actual["folded"]["originalTime"], actual["folded"]["sourceIndices"]):
            self.assertEqual(original, source - 1000)

    def test_empty_exclusion_invalid_parameters_and_independent_storage(self):
        native = transit_core.transit_from_flattened_core
        output = native([0.], [1.], [0.1], [7], [[0., 1.]], 6., 2., 0., 0.5)
        self.assertEqual(output["binned"]["memberOffsets"], [0])
        self.assertEqual(output["folded"]["originalTime"], [])
        for ranges, sigma, period in [([[1., 0.]], 6., 2.), ([], 0., 2.), ([], 6., 0.)]:
            with self.assertRaises(ValueError):
                native([0.], [1.], [0.1], [7], ranges, sigma, period, 0., 0.5)
        with self.assertRaises(ValueError):
            native([0.], [1.], [], [7], [], 6., 2., 0., 0.5)
        output = native([0.], [1.], [0.1], [7], [], 6., 2., 0., 0.5)
        output["flattened"]["sourceIndices"][0] = 99
        self.assertEqual(output["clipped"]["sourceIndices"], [7])

    def test_all_scientific_stages_execute_inside_prepared_callable(self):
        data = {"time": {"dtype": "float64", "values": [0., 1., 2.]},
                "flux": {"dtype": "float32", "byteOrder": ">", "values": [100., 100., 100.]},
                "fluxError": {"dtype": "float32", "byteOrder": ">", "values": [1., 1., 1.]},
                "sourceIndices": {"dtype": "uint32", "values": [7, 8, 9]}}
        options = {**PI_MENSAE_OPTIONS, "excludeTimeRanges": [], "period": 2., "epoch": 0.}
        with patch.object(transit_core.flatten_core, "flatten_lightcurve_core", wraps=transit_core.flatten_core.flatten_lightcurve_core) as flatten, \
             patch.object(transit_core, "transit_from_flattened_core", wraps=transit_core.transit_from_flattened_core) as remaining:
            run = transit_core.prepare_benchmark_callable(data, options)
            self.assertEqual((flatten.call_count, remaining.call_count), (0, 0))
            first, second = run(), run()
            self.assertEqual((flatten.call_count, remaining.call_count), (2, 2))
            self.assertIsNot(first["flattened"]["flux"], second["flattened"]["flux"])

    def test_full_real_sector_matches_fresh_native_lightkurve_at_every_stage(self):
        data, _ = prepare_pi_mensae_dataset()
        self.assertEqual((data["flux"]["dtype"], data["flux"]["byteOrder"]), ("float32", ">"))
        python_provider = load_provider("transit_pyo3_test_provider", BENCHMARK / "python-fast-provider/provider.py")
        reference_provider = load_provider("transit_lightkurve_test_provider", BENCHMARK / "lightkurve-provider.py")
        case = {"id": "transit-pi-mensae-tutorial", "operation": "workflow.transit", "datasetId": data["id"], "options": PI_MENSAE_OPTIONS}
        actual = python_provider.prepare_callable(data, case)()
        reference = reference_provider.prepare_callable(data, case, validation=True)[0]()
        actual_fields = python_provider.canonical_output("workflow.transit", actual)["fields"]
        reference_fields = reference_provider.canonical_output("workflow.transit", reference)["fields"]
        self.assertEqual(set(actual_fields), REQUIRED_FIELDS["workflow.transit"])
        differences, _, skipped = compare_fields_with_policy(reference_fields, actual_fields, PI_MENSAE_VALIDATION)
        self.assertEqual(differences, [])
        self.assertEqual(skipped, [])
        for stage in ("flattened", "masked", "clipped", "folded"):
            self.assertEqual(actual_fields[f"{stage}.sourceIndices"], reference_fields[f"{stage}.sourceIndices"])
        self.assertEqual(actual["binned"]["memberSourceIndices"], actual["folded"]["sourceIndices"])


if __name__ == "__main__":
    unittest.main()
