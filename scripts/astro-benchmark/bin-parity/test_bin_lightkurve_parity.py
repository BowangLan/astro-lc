"""Independent Lightkurve oracle for the shared Rust equal-duration bin kernel.

Run explicitly with --download once; unittest never accesses the network.
The compiled binding is mandatory (no Python fallback).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import platform
import json
from pathlib import Path
import sys
import unittest

import astropy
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


EVIDENCE = []


class LightkurveBinParityTests(unittest.TestCase):
    def compare(self, time, flux, errors, width, label="synthetic"):
        self.assertTrue(bin_core.bin_lightcurve_core.__module__.startswith("fa_"), "compiled Rust required")
        time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
        errors = None if errors is None else np.asarray(errors, dtype=float)
        indices = np.arange(len(time), dtype=np.uint32) * 3 + 7
        actual = bin_core.bin_lightcurve_core(time.tolist(), flux.tolist(),
                                            None if errors is None else errors.tolist(), indices.tolist(), width)
        curve = lk.LightCurve(time=time, flux=flux, flux_err=errors, time_format="bkjd")
        reference = curve.bin(time_bin_size=width * u.day)
        # Sequential Rust versus NumPy reductions may differ in their final bits.
        # Compensated Astropy midpoint arithmetic is exact; reductions allow final-bit NumPy order differences.
        np.testing.assert_array_equal(actual["time"], reference.time.value)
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
        errors_for_hash = np.asarray([] if errors is None else errors, dtype=float)
        EVIDENCE.append({"label": label, "inputRows": len(time), "binSize": width,
                         "inputSha256": hashlib.sha256(time.tobytes() + flux.tobytes() + errors_for_hash.tobytes()).hexdigest(),
                         "bins": len(counts), "fields": {"counts": "exact", "memberOffsets": "exact", "memberSourceIndices": "exact",
                         **{name: {"status": "exact" if name == "time" else "within-tolerance", "maxAbsoluteDifference": float(np.max(np.abs(np.asarray(actual[name])[np.isfinite(expected)] - expected[np.isfinite(expected)]), initial=0))}
                            for name, expected in (("time", reference.time.value), ("flux", reference.flux.value), ("fluxError", reference.flux_err.value))}}})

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
                                self.compare(table["TIME"][rows], flux, errors if use_errors else None, width, f"{product['id']}:{column}:errors={use_errors}")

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
                self.compare(time, flux, errors, float(rng.choice([.03, .125, .5, 2.])), f"seeded:{case}")

    def test_interior_edges(self):
        for origin in (0., -10., 1500.):
            for width in (.125, .5, 1., .1, 5/1440):
                for last in (4., 4.5):
                    time = origin + np.array([0., .5, 1., 2., 3., last]) * width
                    with self.subTest(origin=origin, width=width, last=last):
                        self.compare(time, np.arange(len(time), dtype=float), np.ones(len(time)), width, f"edge:origin={origin}:last={last}")

    def test_dense_and_adjacent_edges(self):
        for origin in (-10., 0., 1500.):
            for width in (.03, .1, .125, .2, 5/1440):
                time = origin + np.arange(21, dtype=float) * width
                for direction in (None, -np.inf, np.inf):
                    values = time.copy() if direction is None else np.nextafter(time, direction)
                    values[0] = time[0]
                    with self.subTest(origin=origin, width=width, direction=direction):
                        self.compare(values, np.arange(len(values), dtype=float), None, width, f"adjacent-edge:origin={origin}:direction={direction}")

    def test_missingness_infinity_and_scatter(self):
        for flux in ([1., np.nan, 3., 5., 7.], [1., np.inf, 3., 5., 7.], [np.nan] * 5):
            for errors in (None, [np.nan] * 5, [1., np.nan, 2., np.inf, 3.]):
                with self.subTest(flux=flux, errors=errors):
                    self.compare([0., .25, .5, 1., 1.5], flux, errors, .5, "missingness")

    def test_robust_extensions_where_upstream_rejects(self):
        for time in ([0.], [-1., -1.], [0., 1., 1., 2.]):
            flux = np.arange(len(time), dtype=float)
            actual = bin_core.bin_lightcurve_core(list(time), flux.tolist(), None, list(range(len(time))), 1.)
            self.assertEqual(sum(actual["counts"]), len(time))
            self.assertEqual(actual["memberSourceIndices"], list(range(len(time))))
            with self.assertRaises((IndexError, ValueError)):
                lk.LightCurve(time=time, flux=flux, time_format="bkjd").bin(time_bin_size=1.)
        actual = bin_core.bin_lightcurve_core([0., 1., 1., 2.], [0., 1., 2., 3.], None, [0, 1, 2, 3], 1.)
        self.assertEqual(actual["counts"], [1, 3])
        self.assertEqual(actual["flux"], [0., 2.])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report", type=Path)
    started = datetime.now(timezone.utc).isoformat()
    args, rest = parser.parse_known_args()
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True)
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report and result.wasSuccessful():
        from prepare_data import digest
        sources = [{"id": product["id"], "url": product["url"], "sha256": digest(acquire(CACHE, product, download=False)[0])} for product in PRODUCTS]
        report = {"schemaVersion": 1, "startedAt": started, "completedAt": datetime.now(timezone.utc).isoformat(),
                  "scope": "equal-duration; sorted finite float64 day times; nonzero span; NaN-aware mean and RMS errors; exact membership; duplicate interior boundaries and zero span are robust extensions, not oracle parity",
                  "environment": {"platform": platform.platform(), "lightkurve": lk.__version__, "astropy": astropy.__version__, "numpy": np.__version__, "kernel": bin_core.implementation_version()},
                  "selection": "All finite TIME rows; stable ascending TIME; SAP and PDCSAP with/without original errors; no subsampling or quality filtering",
                  "tolerances": {"time": {"atol": 0, "rtol": 0}, "flux": {"rtol": 2e-13, "atol": 1e-12}, "fluxError": {"rtol": 2e-13, "atol": 1e-12}},
                  "sources": sources, "seed": 20261202,
                  "rustSources": {str(path.relative_to(ROOT)): digest(path) for path in
                                  [ROOT / "crates/astro-lightcurve/src/bin.rs", ROOT / "crates/astro-lightcurve/src/fold_input.rs"]},
                  "bindingBinarySha256": digest(Path(sys.modules[bin_core.bin_lightcurve_core.__module__].__file__)),
                  "testSourceSha256": digest(Path(__file__)), "cases": EVIDENCE}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
