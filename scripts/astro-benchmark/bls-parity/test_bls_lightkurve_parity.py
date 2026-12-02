"""Held-out native Rust BLS comparisons against fresh Lightkurve, never recordings."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import platform
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import astropy
import lightkurve as lk
import numpy as np
from astropy.io import fits

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
from prepare_data import ROOT, acquire, vector

CACHE = ROOT / ".cache/astro-benchmark/operation-parity"
PRODUCTS = [p for p in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())["products"]
            if p["id"] in {"kepler-lc", "k2-lc", "tess-lc"}]


EVIDENCE = []


class LightkurveBlsParityTests(unittest.TestCase):
    def compare(self, time, flux, errors, durations, trials, label):
        time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
        minimum, maximum = .5, max(.75, min(10., (time[-1] - time[0]) / 2))
        span = float(time[-1] - time[0])
        step = (1 / minimum - 1 / maximum) / (trials - 1)
        factor = step * span ** 2 / min(durations)
        # Independently construct the common inverse-frequency grid. Rust must
        # generate the same grid itself from the options, inside its API call.
        step = factor * min(durations) / span ** 2
        count = 1 + int(np.floor((1 / minimum - 1 / maximum) / step))
        periods = 1 / (1 / minimum - step * np.arange(count, dtype=float))
        data = {"id": "held-out", "kind": "lightcurve", "time": vector(time), "flux": vector(flux),
                "sourceIndices": {"dtype": "uint32", "values": list(range(len(time)))}}
        if errors is not None:
            data["fluxError"] = vector(errors)
        options = {"minimumPeriod": minimum, "maximumPeriod": maximum, "frequencyFactor": factor,
                   "durations": durations, "flatten": False}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps(data, allow_nan=False))
            request = {"schemaVersion": 1, "case": {"id": "held-out", "datasetId": "held-out",
                       "operation": "periodogram.bls", "options": options}, "datasetPath": str(path),
                       "warmup": 0, "samples": 1, "minSampleMs": 0, "maxBatchIterations": 1}
            run = subprocess.run([str(ROOT / "target/release/astro-benchmark-rust")], input=json.dumps(request),
                                 text=True, capture_output=True, check=True, timeout=60, cwd=ROOT)
        response = json.loads(run.stdout)
        self.assertEqual(response["status"], "ok", response)
        self.assertNotIn("validationError", response)
        actual = response["validationOutput"]["fields"]
        self.assertEqual(set(actual), {"period", "power", "duration", "transitTime"})
        reference = lk.LightCurve(time=time, flux=flux, flux_err=errors, time_format="bkjd").to_periodogram(
            method="bls", period=periods, duration=durations)
        defined = np.isfinite(reference.power.value)
        for field, expected in {"period": reference.period.value, "power": reference.power.value,
                                "duration": reference.duration.value, "transitTime": reference.transit_time.value}.items():
            # Keep benchmark BLS's zero-tolerance policy. Check every trial, not
            # merely the peak, which could conceal a wrong search surface.
            left = np.asarray(actual[field], dtype=float)
            if field in {"duration", "transitTime"}:
                # Astropy _impl.pyx allocates np.empty_like; bls.c writes these
                # only after a valid fit. Comparing no-fit metadata would read
                # uninitialized memory, not an algorithm result.
                np.testing.assert_array_equal(left[defined], expected[defined], err_msg=field)
                np.testing.assert_array_equal(left[~defined], 0. if field == "duration" else time[0], err_msg=field)
            else:
                np.testing.assert_array_equal(left, expected, err_msg=field)

        EVIDENCE.append({"label": label, "inputRows": len(time),
                         "inputSha256": hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                         "options": options, "trialCount": len(periods),
                         "undefinedReferenceMetadataTrials": np.flatnonzero(~defined).tolist(),
                         "fields": {field: {"length": len(actual[field]),
                                            "compared": int(defined.sum()) if field in {"duration", "transitTime"} else len(periods),
                                            "status": "exact"} for field in actual}})

    def test_full_mission_curves(self):
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                table = hdul[1].data
                for column in ("SAP_FLUX", "PDCSAP_FLUX"):
                    rows = np.flatnonzero(np.isfinite(table["TIME"]) & np.isfinite(table[column]) &
                                          np.isfinite(table[column + "_ERR"]) & (table[column + "_ERR"] > 0))
                    rows = rows[np.argsort(table["TIME"][rows], kind="stable")]
                    for durations, trials in (([.05], 31), ([.05, .1, .2], 127), ([.1, .2], 257)):
                        for weighted in (False, True):
                            with self.subTest(product=product["id"], column=column, durations=durations, trials=trials, weighted=weighted):
                                self.compare(table["TIME"][rows], table[column][rows],
                                             np.asarray(table[column + "_ERR"][rows], dtype=float) if weighted else None,
                                             durations, trials, f"{product['id']}:{column}:weighted={weighted}")

    def test_minimal_and_regular_sampling(self):
        for n in (5, 6, 8, 64):
            time = np.linspace(0., 4., n)
            flux = 1. + .01 * np.sin(time * 3.)
            for weighted in (False, True):
                with self.subTest(n=n, weighted=weighted):
                    self.compare(time, flux, np.full(n, .001) if weighted else None,
                                 [.05, .1], 9, f"regular:{n}:weighted={weighted}")

    def test_seeded_transits_noise_gaps_duplicates_and_odd_even_lengths(self):
        rng = np.random.default_rng(20261202)
        for case in range(48):
            n = 200 + case
            time = np.sort(rng.uniform(0, 27, n)) + [0., 1300., 2450.][case % 3]
            time[20] = time[19]
            time[100:] += 2
            period = [1.7, 3.2, 6.27][case % 3]
            flux = rng.normal(1., .001, n)
            if case % 4:
                flux[((time - time[0]) % period) < .12] -= .01
            errors = rng.uniform(.0005, .002, n) if case % 2 else None
            with self.subTest(case=case):
                self.compare(time, flux, errors, [.05, .1, .2], [2, 3, 7, 8, 9, 31, 127, 257][case % 8], f"seeded:{case}")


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
        sources = [{"id": product["id"], "filename": product["filename"], "url": product["url"],
                    "sha256": digest(acquire(CACHE, product, download=False)[0])} for product in PRODUCTS]
        report = {"schemaVersion": 1, "startedAt": started,
                  "completedAt": datetime.now(timezone.utc).isoformat(),
                  "scope": "periodogram.bls; fast likelihood; oversample=10; explicit inverse-frequency grid; flatten=false; finite float64 inputs; positive finite errors or absent errors",
                  "environment": {"platform": platform.platform(), "python": platform.python_version(),
                                  "lightkurve": lk.__version__, "astropy": astropy.__version__, "numpy": np.__version__},
                  "sources": sources, "seed": 20261202,
                  "selection": "All finite TIME/selected flux/error rows with positive error; stable ascending TIME; no quality mask or subsampling; SAP_FLUX and PDCSAP_FLUX promoted to float64",
                  "rustBinarySha256": digest(ROOT / "target/release/astro-benchmark-rust"),
                  "testSourceSha256": digest(Path(__file__)),
                  "rustSources": {str(path.relative_to(ROOT)): digest(path) for path in sorted(
                      (BENCHMARK_DIR / "rust-provider/src").rglob("*.rs"))},
                  "rustc": subprocess.run(["rustc", "--version"], text=True, capture_output=True, check=True).stdout.strip(),
                  "cases": EVIDENCE}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
