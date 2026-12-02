"""Fresh Lightkurve oracle for shared Rust and production TypeScript clipping."""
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
from astropy.utils.compat.optional_deps import HAS_BOTTLENECK
import lightkurve as lk
import numpy as np

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK))
from prepare_data import ROOT, acquire, digest

BINDING_DIR = BENCHMARK / "python-fast-provider/ops/bin/.fast/lib"
sys.path.insert(0, str(BINDING_DIR))
import fa_bin_core_bin_lightcurve_core as native

CACHE = ROOT / ".cache/astro-benchmark/operation-parity"
PRODUCTS = [p for p in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())["products"]
            if p["id"] in {"kepler-lc", "k2-lc", "tess-lc"}]
EVIDENCE = []
TS_CASES = []
TS_EXPECTED = []


def encoded(values):
    return [float(v) if np.isfinite(v) else "NaN" if np.isnan(v) else "Infinity" if v > 0 else "-Infinity" for v in values]


class OutlierParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if HAS_BOTTLENECK:
            raise RuntimeError("This receipt targets the pinned NumPy reduction backend, not optional bottleneck")

    def compare(self, values, sigma, label, time=None, error=None):
        flux = np.asarray(values, dtype=np.float64)
        n = len(flux)
        time = np.arange(n, dtype=float) / 48 if time is None else np.asarray(time, dtype=float)
        error = np.linspace(.001, .002, n) if error is None else np.asarray(error, dtype=float)
        source = np.arange(n, dtype=np.uint32) * 3 + 7
        curve = lk.LightCurve(time=time, flux=flux, flux_err=error, time_format="bkjd")
        curve["source_index"] = source
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference, rejected = curve.remove_outliers(sigma=float(sigma), maxiters=5, return_mask=True)
        expected = np.asarray(rejected, dtype=bool)
        actual = native.outlier_mask_core(flux.tolist(), float(sigma))
        np.testing.assert_array_equal(actual, expected, err_msg=label)
        # Check actual Rust selected columns, not merely a Python reconstruction
        # from the Rust mask. This executes the production composition helper.
        output = native.transit_from_flattened_core(time.tolist(), flux.tolist(), error.tolist(), source.tolist(),
                                                    [], float(sigma), 10., 0., .25)["clipped"]
        for key, values in {"time": reference.time.value, "flux": reference.flux.value,
                            "fluxError": reference.flux_err.value, "sourceIndices": reference["source_index"]}.items():
            np.testing.assert_array_equal(output[key], values, err_msg=f"{label}:{key}")
        TS_CASES.append({"flux": encoded(flux), "sigma": float(sigma)})
        TS_EXPECTED.append(expected.tolist())
        EVIDENCE.append({"label": label, "inputRows": n, "sigma": float(sigma),
                         "inputSha256": hashlib.sha256(flux.tobytes() + time.tobytes() + error.tobytes()).hexdigest(),
                         "rejectedCount": int(expected.sum()),
                         "maskSha256": hashlib.sha256(expected.tobytes()).hexdigest(),
                         "fields": {key: "exact" for key in ("mask", "time", "flux", "fluxError", "sourceIndices")}})

    def test_full_real_curves(self):
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                data = hdul[1].data
                rows = np.flatnonzero(np.isfinite(data["TIME"]))
                rows = rows[np.argsort(data["TIME"][rows], kind="stable")]
                for column in ("SAP_FLUX", "PDCSAP_FLUX"):
                    for sigma in (1., 2., 3., 5., 6., 10.):
                        with self.subTest(product=product["id"], column=column, sigma=sigma):
                            self.compare(data[column][rows], sigma, f"{product['id']}:{column}:{sigma}",
                                         data["TIME"][rows], data[column + "_ERR"][rows])

    def test_seeded_threshold_adjacent_decisions(self):
        rng = np.random.default_rng(20261202)
        for case in range(200):
            flux = rng.normal(1., .1, 15 + case % 40)
            sigma = np.max(np.abs(flux - np.median(flux))) / np.std(flux)
            for direction, value in (("below", np.nextafter(sigma, 0.)), ("at", sigma), ("above", np.nextafter(sigma, np.inf))):
                with self.subTest(case=case, direction=direction):
                    self.compare(flux, value, f"threshold:{case}:{direction}")

    def test_seeded_active_clipping_and_missingness(self):
        rng = np.random.default_rng(20261203)
        for case in range(160):
            n = 5 + case * 3
            baseline = [0., 1., 1e5, 1e12][case % 4]
            scale = [.001, .1, 1., 1e4][case % 4]
            flux = baseline + rng.normal(0., scale, n)
            flux[-1] += 100 * scale
            if case % 2:
                flux[n // 2] -= 10 * scale
            if case % 3 == 0:
                flux[1] = np.nan
            if case % 5 == 0:
                flux[2] = np.inf
            if case % 7 == 0:
                flux[3] = -np.inf
            sigma = [.2, .5, 1., 2., 3., 5., 6., 10.][case % 8]
            with self.subTest(case=case):
                self.compare(flux, sigma, f"seeded:{case}")

    def test_empty_constant_extreme_and_iterative_controls(self):
        cases = [[1.], [1., 100.], [7.] * 101, [np.nan, np.inf, -np.inf],
                 [-0., 0., 0., -0.], [1.] * 100 + [1.1, 10., np.nan, np.inf],
                 [1.] * 100 + [20., 100., -100.], [1e308] * 10,
                 [1e308, -1e308, 0., 1e307], [1e-300, 2e-300, 9e-300],
                 [np.nextafter(0., 1.), 0., -np.nextafter(0., 1.)]]
        for case, flux in enumerate(cases):
            for sigma in (.5, 1., 3., 5., 6.):
                with self.subTest(case=case, sigma=sigma):
                    self.compare(flux, sigma, f"edge:{case}:{sigma}")

    def test_empty_is_an_explicit_robust_extension(self):
        for sigma in (.5, 1., 3., 5., 6.):
            self.assertEqual(native.outlier_mask_core([], sigma), [])
            with self.assertRaises(ValueError):
                lk.LightCurve(time=[], flux=[], time_format="bkjd").remove_outliers(sigma=sigma, return_mask=True)
            TS_CASES.append({"flux": [], "sigma": sigma})
            TS_EXPECTED.append([])

    def test_invalid_sigma_is_explicit_rust_validation(self):
        for sigma in (0., -1., np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                native.outlier_mask_core([1., 2.], sigma)

    def test_z_typescript_masks_match_same_fresh_oracles(self):
        result = subprocess.run(["bun", str(Path(__file__).parent / "typescript-outlier-provider.ts")],
                                input=json.dumps(TS_CASES, allow_nan=False), text=True, capture_output=True,
                                check=True, timeout=60, cwd=ROOT)
        self.assertEqual(json.loads(result.stdout), TS_EXPECTED)
        self.assertGreater(len(TS_CASES), 800)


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
        sources = [{"id": p["id"], "url": p["url"], "sha256": digest(acquire(CACHE, p, False)[0])} for p in PRODUCTS]
        paths = ["crates/astro-lightcurve/src/transit.rs", "crates/astro-lightcurve/Cargo.toml",
                 "crates/astro-python/src/lib.rs", "crates/astro-numerics/src/summation.rs", "Cargo.lock",
                 "apps/web/src/lib/lightcurve/outliers/remove-outliers.ts",
                 "apps/web/src/lib/photometry/sap/sap-numerics.ts"]
        report = {"schemaVersion": 1, "startedAt": started, "completedAt": datetime.now(timezone.utc).isoformat(),
                  "scope": "symmetric finite positive sigma, median center, population std, axis=None, five iterations; float64 computation and NumPy backend without bottleneck; exact final masks and selected columns",
                  "environment": {"platform": platform.platform(), "lightkurve": lk.__version__, "astropy": astropy.__version__, "numpy": np.__version__, "bottleneck": HAS_BOTTLENECK,
                                  "kernel": native.implementation_version()},
                  "sources": sources, "selection": "All finite TIME rows; stable ascending TIME; full SAP/PDC and original errors promoted to float64; nonfinite flux retained for rejection testing; no quality/subsampling",
                  "rustSources": {p: digest(ROOT / p) for p in paths},
                  "testSourceSha256": digest(Path(__file__)), "typescriptProviderSha256": digest(Path(__file__).parent / "typescript-outlier-provider.ts"),
                  "bindingBinarySha256": digest(Path(native.__file__)),
                  "acceptance": "Exact masks/time/flux/fluxError/sourceIndices; no tolerance. Every successful case also compares actual production TypeScript masks.",
                  "validationOnly": "Five invalid sigma checks are Rust contract validation, not upstream API parity",
                  "robustExtensions": "Five empty-curve controls assert upstream ValueError and deterministic empty Rust/TypeScript masks; not parity comparisons",
                  "cases": EVIDENCE}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
