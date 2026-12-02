"""Independent Lightkurve oracle for the shared Rust equal-duration bin kernel.

Run explicitly with --download once; unittest never accesses the network.
The compiled binding is mandatory (no Python fallback).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import unittest

import astropy.units as u
from astropy.io import fits
from astropy.timeseries import TimeSeries, aggregate_downsample
import lightkurve as lk
import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
from prepare_data import acquire, ROOT

BIN_DIR = BENCHMARK_DIR / "python-fast-provider/ops/bin"
sys.path.insert(0, str(BIN_DIR))
import bin_core

CACHE = ROOT / ".cache/astro-benchmark/operation-parity"
PRODUCTS = [p for p in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())["products"]
            if p["id"] in {"kepler-lc", "k2-lc", "tess-lc"}]


class LightkurveBinParityTests(unittest.TestCase):
    def compare(self, time, flux, errors, width):
        self.assertTrue(bin_core.bin_lightcurve_core.__module__.startswith("fa_"), "compiled Rust required")
        time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
        errors = None if errors is None else np.asarray(errors, dtype=float)
        indices = np.arange(len(time), dtype=np.uint32) * 3 + 7
        actual = bin_core.bin_lightcurve_core(time.tolist(), flux.tolist(),
                                            None if errors is None else errors.tolist(), indices.tolist(), width)
        curve = lk.LightCurve(time=time, flux=flux, flux_err=errors, time_format="bkjd")
        reference = curve.bin(time_bin_size=width * u.day)
        # Sequential Rust versus NumPy reductions may differ in their final bits.
        # Absolute time budget is < 5 microseconds (Astropy cumulative edges); flux budget is relative 2e-13.
        np.testing.assert_allclose(actual["time"], reference.time.value, rtol=0, atol=5e-11)
        np.testing.assert_allclose(actual["flux"], reference.flux.value, rtol=2e-13, atol=1e-12)
        np.testing.assert_allclose(actual["fluxError"], reference.flux_err.value, rtol=2e-13, atol=1e-12)
        # Use Astropy's own grouping, not our edge arithmetic, to collect exact
        # membership. It is the grouping backend invoked by LightCurve.bin.
        groups = []
        def collect(values):
            groups.append(np.asarray(values).astype(int).tolist())
            return len(values)
        ts = TimeSeries(time=curve.time, data={"source": indices})
        ts.primary_key = ("time",)
        grouped = aggregate_downsample(ts, time_bin_size=width * u.day, aggregate_func=collect)
        counts = np.ma.filled(grouped["source"], 0).astype(int).tolist()
        self.assertEqual(actual["counts"], counts)
        self.assertEqual(actual["memberOffsets"], [0] + np.cumsum(counts).tolist())
        self.assertEqual(actual["memberSourceIndices"], [i for group in groups for i in group])
        self.assertEqual(actual["binStart"], time[0])
        self.assertEqual(actual["binSize"], width)

    def test_full_mission_curves(self):
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                table = hdul[1].data
                rows = np.flatnonzero(np.isfinite(table["TIME"]))
                rows = rows[np.argsort(table["TIME"][rows], kind="stable")]
                for column in ("SAP_FLUX", "PDCSAP_FLUX"):
                    flux = np.asarray(table[column][rows], dtype=float)
                    errors = np.asarray(table[column + "_ERR"][rows], dtype=float)
                    for width in (5 / 1440, 0.1, 1.0):
                        for use_errors in (True, False):
                            with self.subTest(product=product["id"], column=column, width=width, errors=use_errors, rows=len(rows)):
                                self.compare(table["TIME"][rows], flux, errors if use_errors else None, width)

    def test_seeded_irregular_curves(self):
        rng = np.random.default_rng(20261202)
        for case in range(60):
            time = np.cumsum(rng.uniform(0.001, 0.1, 200)) + rng.choice([-10., 0., 1500.])
            time[20] = time[19]  # duplicates
            time[100:] += 2  # gap / empty bins
            flux = rng.normal(1, .1, len(time))
            flux[rng.choice(len(time), 10, replace=False)] = np.nan
            errors = rng.uniform(.001, .02, len(time))
            errors[rng.choice(len(time), 20, replace=False)] = np.nan
            if case % 3 == 0:
                errors[:] = np.nan
            with self.subTest(case=case):
                self.compare(time, flux, errors, float(rng.choice([.03, .125, .5, 2.])))

    def test_known_interior_edge_divergence(self):
        # This is a real semantic difference, not floating-point noise. Preserve
        # the counterexample rather than claiming unrestricted bin parity.
        actual = bin_core.bin_lightcurve_core([0., 1., 2.], [1., 3., 5.], None, [0, 1, 2], 1.)
        reference = lk.LightCurve(time=[0., 1., 2.], flux=[1., 3., 5.], time_format="bkjd").bin(time_bin_size=1.)
        self.assertEqual(actual["flux"], [2., 5.])
        np.testing.assert_array_equal(reference.flux.value, [1., 4.])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args, rest = parser.parse_known_args()
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True)
    unittest.main(argv=[sys.argv[0]] + rest)
