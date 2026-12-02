"""Fresh Lightkurve oracle for shared Rust and production TypeScript day folding."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import unittest
import warnings

import astropy
from astropy.io import fits
import lightkurve as lk
import numpy as np

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK))
from prepare_data import ROOT, acquire, digest
sys.path.insert(0, str(BENCHMARK / "python-fast-provider/ops/bin/.fast/lib"))
import fa_bin_core_bin_lightcurve_core as native

CACHE = ROOT / ".cache/astro-benchmark/operation-parity"
PRODUCTS = [p for p in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())["products"]
            if p["id"] in {"kepler-lc", "k2-lc", "tess-lc"}]
EVIDENCE = []
TS_CASES = []
TS_EXPECTED = []


def encoded(values):
    return [float(v) if np.isfinite(v) else "NaN" if np.isnan(v) else "Infinity" if v > 0 else "-Infinity" for v in values]


class FoldParityTests(unittest.TestCase):
    def compare(self, time, flux, error, period, epoch, label, time_format="bkjd", default_epoch=False):
        time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
        error = None if error is None else np.asarray(error, dtype=float)
        source = np.arange(len(time), dtype=np.uint32) * 3 + 7
        curve = lk.LightCurve(time=time, flux=flux, flux_err=error, time_format=time_format)
        curve["source_index"] = source
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = curve.fold(period=float(period)) if default_epoch else curve.fold(period=float(period), epoch_time=float(epoch))
        actual = native.fold_lightcurve_core(time.tolist(), flux.tolist(), None if error is None else error.tolist(),
                                             source.tolist(), float(period), float(epoch))
        expected = {"time": reference.time.value, "originalTime": reference.time_original.value,
                    "flux": reference.flux.value, "sourceIndices": np.asarray(reference["source_index"])}
        if error is not None:
            expected["fluxError"] = reference.flux_err.value
        else:
            self.assertIsNone(actual["fluxError"])
            self.assertTrue(np.all(np.isnan(reference.flux_err.value)))
        for key, values in expected.items():
            np.testing.assert_array_equal(actual[key], values, err_msg=f"{label}:{key}")
        TS_CASES.append({"time": encoded(time), "flux": encoded(flux), "fluxError": None if error is None else encoded(error),
                         "sourceIndices": source.tolist(), "period": float(period), "epoch": float(epoch), "defaultEpoch": default_epoch})
        TS_EXPECTED.append({key: encoded(values) for key, values in expected.items()})
        EVIDENCE.append({"label": label, "inputRows": len(time), "period": float(period), "epoch": float(epoch), "timeFormat": time_format, "defaultEpoch": default_epoch,
                         "inputSha256": hashlib.sha256(time.tobytes() + flux.tobytes() + (b"" if error is None else error.tobytes())).hexdigest(),
                         "phaseSha256": hashlib.sha256(np.asarray(actual["time"], dtype=float).tobytes()).hexdigest(),
                         "fields": {key: "exact" for key in expected}, "errors": "absent" if error is None else "aligned"})

    def test_full_real_curves(self):
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                data = hdul[1].data
                rows = np.flatnonzero(np.isfinite(data["TIME"]))
                rows = rows[np.argsort(data["TIME"][rows], kind="stable")]
                time = np.asarray(data["TIME"][rows], dtype=float)
                for column in ("SAP_FLUX", "PDCSAP_FLUX"):
                    for period, epoch in ((.1, time[0]), (3.2, time[0] + .123), (6.27, 1325.504)):
                        for errors in (True, False):
                            with self.subTest(product=product["id"], column=column, period=period, errors=errors):
                                self.compare(time, data[column][rows], data[column + "_ERR"][rows] if errors else None,
                                             period, epoch, f"{product['id']}:{column}:{period}:errors={errors}",
                                             time_format="btjd" if product["id"] == "tess-lc" else "bkjd")

    def test_seeded_irregular_unsorted_and_missing_measurements(self):
        rng = np.random.default_rng(20261202)
        for case in range(120):
            n = [2, 5, 20, 127, 256, 1001][case % 6]
            time = np.cumsum(rng.uniform(.0001, .1, n)) + [-10000., -10., 0., 1300., 2450., 1e6][case % 6]
            if n > 5:
                time[3] = time[2]
                time[n // 2:] += 2
            if case % 2:
                rng.shuffle(time)
            flux = rng.normal(1., .01, n)
            if n > 5:
                flux[0] = np.nan
                flux[1] = np.inf
                flux[2] = -np.inf
            error = None if case % 3 == 0 else rng.uniform(.001, .002, n)
            if error is not None and n > 5:
                error[1] = np.nan
                error[2] = np.inf
            period = [.0001, .1, .75, 2., 6.27, 27.][(case // 6) % 6]
            epoch = [time[0], 0., time[0] - 100.123][case % 3]
            with self.subTest(case=case):
                self.compare(time, flux, error, period, epoch, f"seeded:{case}")

    def test_exact_wrap_nextafter_and_stable_ties(self):
        for period in (.001, .1, .5, 1., 2., 6.27):
            for origin in (-1000., 0., 1300., 1e6):
                centers = np.arange(-20, 21, dtype=float) * period / 2 + origin
                time = np.sort(np.r_[centers, np.nextafter(centers, -np.inf), np.nextafter(centers, np.inf), centers])
                with self.subTest(period=period, origin=origin):
                    self.compare(time, np.arange(len(time), dtype=float), np.full(len(time), .01), period, origin,
                                 f"edges:{period}:{origin}")
        for n in (1, 5, 20, 100, 1000):
            for reverse in (False, True):
                time = np.arange(n, dtype=float)[::-1] if reverse else np.arange(n, dtype=float)
                with self.subTest(n=n, reverse=reverse):
                    self.compare(time, np.arange(n, dtype=float), None, 2., 0., f"ties:{n}:reverse={reverse}")

    def test_distinct_compensated_phases_with_identical_float64_values(self):
        self.compare([-0.25638267591096436, -0.2563826759109644], [1., 2.], [.01, .02],
                     2.713, 1.1, "distinct-parts-identical-float64")

    def test_linear_jd_btjd_and_default_epoch(self):
        for fmt, origin in (("jd", 2457000.), ("btjd", 1300.), ("bkjd", 2450.)):
            for period in (.1, 3., 7.1):
                time = np.array([.123456789012345, 1.125, -2.75, 1000.125]) + origin
                with self.subTest(format=fmt, period=period):
                    self.compare(time, [1., 2., 3., 4.], [.01] * 4, period, origin + .123456789,
                                 f"format:{fmt}:{period}", time_format=fmt)
        self.compare([4., 1., 7., 2.5, 5.5], [1., 2., 3., 4., 5.], None, 3., 4., "default-epoch-unsorted", default_epoch=True)

    def test_empty_explicit_epoch_and_omitted_epoch_rejection(self):
        self.compare([], [], None, 2., 0., "empty-explicit-epoch")
        with self.assertRaises((IndexError, ValueError)):
            lk.LightCurve(time=[], flux=[]).fold(period=2.)

    def test_invalid_parameters_and_columns_reject(self):
        for period, epoch in ((0., 0.), (-1., 0.), (np.nan, 0.), (np.inf, 0.), (1e308, 0.), (1., np.nan), (1., np.inf)):
            with self.subTest(period=period, epoch=epoch), self.assertRaises(ValueError):
                native.fold_lightcurve_core([0., 1.], [1., 2.], None, [7, 8], period, epoch)
        for args in (([np.nan], [1.], None, [7]), ([0.], [], None, [7]), ([0.], [1.], [], [7]), ([0.], [1.], None, [])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                native.fold_lightcurve_core(*args, 1., 0.)

    def test_z_production_typescript_matches_same_oracle(self):
        # One process, real production function, and all previously executed oracle cases.
        source = """
import { foldLightCurve } from './apps/web/src/lib/lightcurve/fold/fold-lightcurve';
const cases = await Bun.stdin.json();
const decode = (values) => Float64Array.from(values, (v) => typeof v === 'number' ? v : Number(v));
const encode = (values) => Array.from(values, (v) => Number.isFinite(v) ? v : Number.isNaN(v) ? 'NaN' : v > 0 ? 'Infinity' : '-Infinity');
const output = cases.map(c => {
  const input = {time: decode(c.time), flux: decode(c.flux), sourceIndices: Uint32Array.from(c.sourceIndices),
    fluxError: c.fluxError === null ? undefined : decode(c.fluxError)};
  const result = foldLightCurve(input, c.period, c.defaultEpoch ? undefined : c.epoch);
  const fields = {time: encode(result.time), originalTime: encode(result.originalTime), flux: encode(result.flux), sourceIndices: encode(result.sourceIndices)};
  if (c.fluxError !== null) fields.fluxError = encode(result.fluxError);
  return fields;
});
process.stdout.write(JSON.stringify(output));
"""
        run = subprocess.run(["bun", "-e", source], input=json.dumps(TS_CASES, allow_nan=False), text=True,
                             capture_output=True, check=True, cwd=ROOT, timeout=60)
        actual = json.loads(run.stdout)
        self.assertEqual(len(actual), len(TS_EXPECTED))
        for i, (left, right) in enumerate(zip(actual, TS_EXPECTED)):
            self.assertEqual(left, right, f"TypeScript oracle case {i}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report", type=Path)
    args, rest = parser.parse_known_args()
    started = datetime.now(timezone.utc).isoformat()
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True)
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report and result.wasSuccessful():
        report = {"schemaVersion": 1, "startedAt": started, "completedAt": datetime.now(timezone.utc).isoformat(),
                  "scope": "LightCurve.fold default centered linear-day phase; finite float64 times; positive finite period whose seconds conversion is finite; finite explicit epoch; stable phase sorting and aligned original columns; optional errors preserved",
                  "environment": {"platform": platform.platform(), "lightkurve": lk.__version__, "astropy": astropy.__version__,
                                  "numpy": np.__version__, "kernel": native.implementation_version()},
                  "sources": [{"id": p["id"], "url": p["url"], "sha256": digest(acquire(CACHE, p, download=False)[0])} for p in PRODUCTS],
                  "selection": "Every finite TIME row, stable ascending for real curves; SAP/PDC measurements unchanged and promoted to float64; no quality filtering or subsampling",
                  "seed": 20261202, "acceptance": "Exact numerical equality for phases, original times, flux, supplied errors and source indices; optional absent errors remain None versus native all-NaN default",
                  "sourceHashes": {str(path.relative_to(ROOT)): digest(path) for path in [ROOT / "crates/astro-lightcurve/src/fold_input.rs", ROOT / "crates/astro-lightcurve/src/bin.rs", ROOT / "crates/astro-python/src/lib.rs", ROOT / "apps/web/src/lib/lightcurve/fold/fold-lightcurve.ts", ROOT / "apps/web/src/lib/lightcurve/fold/fold-time-arithmetic.ts"]},
                  "bindingBinarySha256": digest(Path(native.__file__)),
                  "cargoLockSha256": digest(ROOT / "Cargo.lock"),
                  "rustc": subprocess.run(["rustc", "--version"], text=True, capture_output=True, check=True).stdout.strip(),
                  "testSourceSha256": digest(Path(__file__)), "cases": EVIDENCE}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
