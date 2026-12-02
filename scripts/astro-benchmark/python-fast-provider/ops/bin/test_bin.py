"""Run after build_native.py --operation bin; missing native code is an error, not a skip."""
import math
from pathlib import Path
import sys
import unittest

import bin_core


class BinKernelTests(unittest.TestCase):
    def assert_columns_equal(self, actual, expected):
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            a, b = actual[key], expected[key]
            if isinstance(b, list):
                self.assertEqual(len(a), len(b), key)
                for i, (left, right) in enumerate(zip(a, b)):
                    if isinstance(right, float) and math.isnan(right):
                        self.assertTrue(math.isnan(left), f"{key}[{i}]")
                    else:
                        self.assertEqual(left, right, f"{key}[{i}]")
            else:
                self.assertEqual(a, b, key)

    def test_real_extension_and_python_reference_cover_edges_and_missingness(self):
        self.assertTrue(bin_core.bin_lightcurve_core.__module__.startswith("fa_"))
        self.assertEqual(bin_core.implementation_version(), "astro-lightcurve/0.2.0;astro-python/0.1.0")
        cases = [
            ([], [], None, [], 1.0),
            ([2.0], [7.0], None, [13], 1.0),
            ([-1.0, -1.0], [2.0, 4.0], None, [7, 9], 1.0),
            ([0.0, 1.0, 1.25, 3.25], [1.0, 3.0, 5.0, 7.0], [3.0, 4.0, 2.0, 1.0], [5, 8, 10, 12], 1.0),
            ([0.0, 1.0, 1.25, 3.25], [1.0, 3.0, 5.0, 7.0], None, [5, 8, 10, 12], 1.0),
            ([0.0, 1.0, 2.0], [math.nan, 3.0, 5.0], [math.nan, 4.0, math.nan], [0, 1, 2], 1.0),
            ([0.0, 1.0], [1.0, 3.0], [math.nan, math.inf], [0, 1], 1.0),
            ([0.0, math.nextafter(1.0, 0.0), 1.0, math.nextafter(1.0, math.inf), 2.0], [1., 2., 3., 4., 5.], [1.] * 5, [7, 8, 9, 10, 11], 1.0),
        ]
        for args in cases:
            with self.subTest(args=args):
                self.assert_columns_equal(bin_core.bin_lightcurve_core(*args), bin_core.python_bin_lightcurve_core(*args))
        b = bin_core.bin_lightcurve_core(*cases[3])
        self.assertEqual(b["counts"], [1, 2, 0, 1])
        self.assertEqual(b["memberOffsets"], [0, 1, 3, 3, 4])
        self.assertEqual(b["memberSourceIndices"], [5, 8, 10, 12])
        self.assertEqual(b["fluxError"][0], 3.0)
        self.assertEqual(bin_core.bin_lightcurve_core(*cases[-1])["counts"], [2, 3])

    def test_validation_and_storage_are_safe(self):
        for fn in (bin_core.bin_lightcurve_core, bin_core.python_bin_lightcurve_core):
            for size in (0, -1, math.nan, math.inf, 1e-100):
                with self.assertRaises(ValueError):
                    fn([0., 2.], [1., 2.], None, [0, 1], size)
            for args in [([1., 0.], [1., 2.], None, [0, 1], 1.), ([math.nan], [1.], None, [0], 1.), ([0.], [], None, [0], 1.), ([0.], [1.], [], [0], 1.)]:
                with self.assertRaises(ValueError):
                    fn(*args)
            for index in (-1, 2**32):
                with self.assertRaises((ValueError, OverflowError)):
                    fn([0.], [1.], None, [index], 1.)
            indices = [7, 8]
            output = fn([0., 1.], [1., 3.], None, indices, 1.)
            indices[0] = 99
            self.assertEqual(output["memberSourceIndices"], [7, 8])

    def test_finite_inputs_with_unrepresentable_bin_arithmetic_are_rejected(self):
        for fn in (bin_core.bin_lightcurve_core, bin_core.python_bin_lightcurve_core):
            for time, width in [([-1e308, 1e308], 1.), ([0., 1.], 1e308),
                                ([sys.float_info.max, sys.float_info.max], 1e303)]:
                with self.subTest(implementation=fn.__module__, time=time, width=width):
                    with self.assertRaises(ValueError):
                        fn(time, [1., 2.], None, [7, 8], width)

    def test_compensated_folding_setup_matches_reference_and_keeps_ties_stable(self):
        args = ([-2., -1., 0., 1., 2.], [1., 2., 3., 4., 5.], [0.1] * 5, [7, 8, 9, 10, 11], 2., 0.)
        native = bin_core.fold_lightcurve_core(*args)
        self.assert_columns_equal(native, bin_core.python_fold_lightcurve_core(*args))
        self.assertEqual(native["sourceIndices"], [8, 10, 7, 9, 11])
        for period, epoch in [(0., 0.), (math.inf, 0.), (2., math.nan)]:
            with self.assertRaises(ValueError):
                bin_core.fold_lightcurve_core(*args[:4], period, epoch)

    def test_full_real_sector_input_matches_python_reference_exactly(self):
        benchmark_dir = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(benchmark_dir))
        from pi_mensae_dataset import prepare_pi_mensae_dataset
        data, _ = prepare_pi_mensae_dataset()
        time = data["time"]["values"]
        flux = data["flux"]["values"]
        error = data["fluxError"]["values"]
        indices = [int(v) for v in data["sourceIndices"]["values"]]
        args = (time, flux, error, indices, 6.27, 1325.504)
        native = bin_core.fold_lightcurve_core(*args)
        pure = bin_core.python_fold_lightcurve_core(*args)
        self.assert_columns_equal(native, pure)
        output = bin_core.bin_lightcurve_core(native["time"], native["flux"], native["fluxError"], native["sourceIndices"], 5 / 1440)
        expected = bin_core.python_bin_lightcurve_core(pure["time"], pure["flux"], pure["fluxError"], pure["sourceIndices"], 5 / 1440)
        self.assert_columns_equal(output, expected)
        self.assertEqual(len(output["flux"]), 1806)
        self.assertEqual(sum(output["counts"]), 18264)


if __name__ == "__main__":
    unittest.main()
