"""Input-integrity tests; these do not compare scientific algorithm results."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import benchmark
spec = importlib.util.spec_from_file_location("astro_lightkurve_provider", benchmark.HERE / "lightkurve-provider.py")
provider = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provider)


class NativeInputTests(unittest.TestCase):
    def test_native_validation_values_preserve_special_values_and_precision(self):
        import math
        self.assertEqual(provider.encode_validation_values([1 + 2**-52, math.nan, math.inf, -math.inf, -0.0]),
                         [1 + 2**-52, "NaN", "+Infinity", "-Infinity", "-0"])

    def test_native_validation_orders_periods_and_corresponding_power_together(self):
        from types import SimpleNamespace
        import astropy.units as u
        output = SimpleNamespace(period=[2, 1] * u.day, power=[20, 10] * u.dimensionless_unscaled)
        self.assertEqual(provider.canonical_output("periodogram.lomb-scargle", output),
                         {"schemaVersion": 1, "fields": {"period": [1, 2], "power": [10, 20]}})

    def test_native_pixel_operations_verify_the_referenced_fits_before_opening(self):
        with tempfile.TemporaryDirectory(prefix="astro-native-input-") as temporary:
            source = Path(temporary) / "changed.fits"
            source.write_bytes(b"intentionally not the prepared observation")
            for operation in ["photometry.sap", "correctors.pld"]:
                with self.subTest(operation=operation):
                    data = {"sourceFitsPath": str(source),
                            "provenance": {"preparedFitsSha256": "0" * 64}}
                    with self.assertRaisesRegex(ValueError, "Prepared FITS hash mismatch"):
                        provider.prepare_callable(data, {"operation": operation, "options": {}})

    def test_direct_preparation_rejects_an_unignored_repository_cache(self):
        import prepare_data
        target = benchmark.ROOT / "scripts/unignored-benchmark-input-test"
        self.assertFalse(target.exists())
        with self.assertRaisesRegex(ValueError, "Git-ignored"):
            prepare_data.prepare(target, download=False)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
