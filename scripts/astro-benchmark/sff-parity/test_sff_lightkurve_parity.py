"""Independent native Rust SFF comparisons against freshly executed Lightkurve."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
import warnings

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import astropy
import astropy.units as u
from astropy.io import fits
import lightkurve as lk
import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
from prepare_data import ROOT, acquire, digest, vector

CACHE = ROOT / ".cache/astro-benchmark/operation-parity"
PRODUCTS = [product for product in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())["products"]
            if product["id"] in {"kepler-lc", "k2-lc", "tess-lc"}]
BINARY = ROOT / "target/release/astro-benchmark-rust"
EVIDENCE = []
PREPARED = {}


def real_input(product, count=512, dtype=None):
    key = (product["id"], count, dtype)
    if key in PREPARED:
        return PREPARED[key]
    path, _ = acquire(CACHE, product, download=False)
    with fits.open(path, memmap=False) as hdul:
        table = hdul[1].data
        good = np.isfinite(table["TIME"]) & np.isfinite(table["SAP_FLUX"]) & np.isfinite(table["SAP_FLUX_ERR"]) & (table["SAP_FLUX_ERR"] > 0)
        for name in ("MOM_CENTR1", "MOM_CENTR2"):
            good &= np.isfinite(table[name])
        rows = np.flatnonzero(good)
        rows = rows[np.argsort(table["TIME"][rows], kind="stable")]
        if len(rows) > count:
            rows = rows[np.linspace(0, len(rows) - 1, count, dtype=int)]
        data = {"id": product["id"], "kind": "lightcurve", "mission": product["mission"], "unit": "electron / s",
                "time": vector(table["TIME"][rows], "float64"), "flux": vector(table["SAP_FLUX"][rows], dtype),
                "fluxError": vector(table["SAP_FLUX_ERR"][rows], dtype),
                "centroidCol": vector(table["MOM_CENTR1"][rows], "float64"),
                "centroidRow": vector(table["MOM_CENTR2"][rows], "float64"),
                "sourceIndices": {"dtype": "uint32", "values": rows.tolist()}}
    PREPARED[key] = data
    return data


def numeric(descriptor):
    return np.asarray([np.nan if value is None else value for value in descriptor["values"]], dtype=descriptor["dtype"])


def invoke(data, options):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.json"
        path.write_text(json.dumps(data, allow_nan=False))
        request = {"schemaVersion": 1, "case": {"id": "sff-parity", "datasetId": data["id"],
                   "operation": "correctors.sff", "options": options}, "datasetPath": str(path),
                   "warmup": 0, "samples": 1, "minSampleMs": 0, "maxBatchIterations": 1}
        run = subprocess.run([str(BINARY)], input=json.dumps(request), capture_output=True, text=True,
                             timeout=180, check=False, cwd=ROOT)
    return json.loads(run.stdout)


class SffParityTests(unittest.TestCase):
    def compare(self, data, options, label):
        options = {"random_seed": 42, **options}
        response = invoke(data, options)
        flux, error = numeric(data["flux"]), numeric(data["fluxError"]) if "fluxError" in data else None
        if data.get("unit"):
            flux = flux * u.electron / u.s
            error = None if error is None else error * u.electron / u.s
        lc = lk.LightCurve(time=numeric(data["time"]), flux=flux, flux_err=error,
                           centroid_col=numeric(data["centroidCol"]), centroid_row=numeric(data["centroidRow"]),
                           time_format="bkjd")
        lc["source_index"] = np.arange(len(lc), dtype=int)
        native = dict(options)
        seed = native.pop("random_seed")
        if "cadence_mask" in native:
            native["cadence_mask"] = np.asarray(native["cadence_mask"], dtype=bool)
        for name in ("centroid_col", "centroid_row"):
            if name in native:
                native[name] = np.asarray(native[name], dtype=float)
        if "additional_design_matrix" in native:
            native["additional_design_matrix"] = lk.correctors.DesignMatrix(np.asarray(native["additional_design_matrix"]), name="additional")
        reference_error = None
        np.random.seed(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                reference = lk.correctors.SFFCorrector(lc).correct(**native)
            except (ValueError, IndexError, AssertionError) as error:
                if label.startswith("missing:centroid-nan:"):
                    # Pinned SFF removes each default centroid column separately,
                    # leaving unequal arrays when missingness differs by column.
                    # Retain Rust's robust extension, and independently verify its
                    # science via the exact native method with only this initial
                    # selection workaround. This is not unmodified API parity.
                    reference_error = {"type": type(error).__name__, "message": str(error)}
                    corrector = lk.correctors.SFFCorrector(lc)
                    retained = np.isfinite(corrector.lc.centroid_col) & np.isfinite(corrector.lc.centroid_row)
                    corrector.lc = corrector.lc[retained]
                    np.random.seed(seed)
                    reference = corrector.correct(**native)
                else:
                    self.assertEqual(response["status"], "error", f"{label}: reference rejects {error}; {response.get('error')}")
                    EVIDENCE.append({"label": label, "options": options, "status": "both-reject",
                                     "referenceException": type(error).__name__, "rustError": response["error"]})
                    return
        self.assertEqual(response["status"], "ok", f"{label}: {response}")
        self.assertNotIn("validationError", response)
        actual = response["validationOutput"]["fields"]
        self.assertEqual(set(actual), {"flux", "fluxError"})
        metrics = {}
        for field, values in (("flux", reference.flux.value), ("fluxError", reference.flux_err.value)):
            expected = np.full(len(lc), np.nan)
            expected[np.asarray(reference["source_index"], dtype=int)] = values
            left = np.asarray(actual[field], dtype=float)
            self.assertEqual(left.shape, expected.shape)
            np.testing.assert_array_equal(left, expected, err_msg=f"{label}:{field}")
            metrics[field] = {"status": "exact", "length": len(left), "maxAbsoluteDifference": 0.}
        EVIDENCE.append({"label": label, "options": options, "inputRows": len(lc),
                         "inputSha256": hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                         "providerVersion": response["provider"]["version"], "fields": metrics,
                         "status": "upstream-bug-robust-extension" if reference_error else "exact",
                         "referenceException": reference_error})

    def test_real_parameter_interactions(self):
        cases = [("default", {}), ("windows4", {"windows": 4}), ("bins3", {"bins": 3}),
                 ("timescale3", {"timescale": 3.}), ("degree1", {"degree": 1}), ("degree2", {"degree": 2}),
                 ("restore", {"restore_trend": True}), ("sparse", {"sparse": True}),
                 ("sigma3-iterations2", {"sigma": 3, "niters": 2}),
                 ("sigma2-iterations7", {"sigma": 2, "niters": 7}),
                 ("propagated-errors", {"propagate_errors": True}),
                 ("propagated-seed123", {"propagate_errors": True, "random_seed": 123})]
        for product in PRODUCTS:
            data = real_input(product)
            for label, options in cases:
                with self.subTest(product=product["id"], label=label):
                    self.compare(data, options, f"{product['id']}:{label}")

    def test_real_masks_overrides_and_additional_vectors(self):
        for product in PRODUCTS:
            data = real_input(product, 256)
            n = len(data["time"]["values"])
            for label, options in [
                ("masked", {"cadence_mask": (np.arange(n) % 5 != 0).tolist()}),
                ("break", {"breakindex": [n // 3, 2 * n // 3], "windows": 4}),
                ("centroid-overrides", {"centroid_col": data["centroidCol"]["values"], "centroid_row": data["centroidRow"]["values"]}),
                ("additional", {"additional_design_matrix": np.sin(np.arange(n)[:, None] / 7).tolist()}),
            ]:
                with self.subTest(product=product["id"], label=label):
                    self.compare(data, options, f"{product['id']}:{label}")

    def test_full_real_curves_and_storage(self):
        for product in PRODUCTS:
            for label, count, dtype in [("float64", 512, "float64"), ("full", 100000, None)]:
                with self.subTest(product=product["id"], label=label):
                    self.compare(real_input(product, count, dtype), {"windows": 4, "bins": 3, "timescale": 3.}, f"{product['id']}:{label}")

    def test_seeded_synthetic_interactions(self):
        rng = np.random.default_rng(20261202)
        for case in range(18):
            n = 240 + case * 3
            time = np.cumsum(rng.uniform(.06, .12, n))
            if case % 3 == 0:
                time[n // 2:] += 1.5
            roll = np.mod(np.arange(n) / 7., 1.) - .5
            col = 100. + roll * .2 + rng.normal(0, .001, n)
            row = 200. + roll * .1 + roll ** 2 * .1 + rng.normal(0, .001, n)
            flux = 1. + .02 * np.sin(time / 3) + .01 * roll + rng.normal(0, .001, n)
            flux[20] += .1
            error = rng.uniform(.0005, .002, n)
            data = {"id": f"synthetic:{case}", "kind": "lightcurve", "time": vector(time), "flux": vector(flux),
                    "fluxError": vector(error), "centroidCol": vector(col), "centroidRow": vector(row),
                    "sourceIndices": {"dtype": "uint32", "values": list(range(n))}}
            options = {"windows": [4, 10, 20][case % 3], "bins": [3, 5, 7][case % 3],
                       "degree": [1, 2, 3][case % 3], "timescale": [1.5, 3., 5.][case % 3],
                       "restore_trend": case % 2 == 0, "sparse": case % 4 == 0,
                       "sigma": [2., 3., 5.][case % 3], "niters": [1, 3, 7][case % 3],
                       "random_seed": 123 + case}
            with self.subTest(case=case):
                self.compare(data, options, f"synthetic:{case}")

    def test_missing_errors_units_and_partial_source_values(self):
        import copy
        base = real_input(PRODUCTS[1], 256, "float64")
        for label in ("no-errors", "all-nan-errors", "partial-errors", "centroid-nan", "unitless", "float32-errors"):
            data = copy.deepcopy(base)
            if label == "no-errors":
                del data["fluxError"]
            elif label == "all-nan-errors":
                data["fluxError"]["values"] = [None] * 256
            elif label == "partial-errors":
                data["fluxError"]["values"][17] = None
            elif label == "centroid-nan":
                data["centroidCol"]["values"][15] = None
                data["centroidRow"]["values"][19] = None
            elif label == "unitless":
                data.pop("unit")
                data["flux"] = vector(numeric(data["flux"]) / np.median(numeric(data["flux"])))
                data["fluxError"] = vector(numeric(data["fluxError"]) / 20000.)
            elif label == "float32-errors":
                data["fluxError"] = vector(numeric(data["fluxError"]), "float32")
            for propagate in (False, True):
                with self.subTest(label=label, propagate=propagate):
                    self.compare(data, {"windows": 4, "bins": 3, "timescale": 3., "propagate_errors": propagate}, f"missing:{label}:propagate={propagate}")

    def test_masked_fit_with_active_outliers(self):
        import copy
        data = copy.deepcopy(real_input(PRODUCTS[1], 256, "float64"))
        data["flux"]["values"][40] += 50000.
        data["flux"]["values"][81] -= 30000.
        mask = (np.arange(256) % 5 != 0).tolist()
        # The pinned Astropy Quantity conversion drops RegressionCorrector's
        # residual mask. These excluded samples still enter sigma-clip's spread;
        # do not replace that actual oracle behavior with idealized masking.
        self.compare(data, {"cadence_mask": mask, "sigma": 2., "niters": 8}, "active-masked-outliers")

    def test_domain_edges_and_sparse_propagation(self):
        data = real_input(PRODUCTS[1], 512)
        for label, options in [("degree0", {"degree": 0}), ("degree4", {"degree": 4}),
                               ("degree5", {"degree": 5}), ("bins1", {"bins": 1}),
                               ("windows2", {"windows": 2}), ("deprecated-polyorder", {"polyorder": 5}),
                               ("all-masked", {"cadence_mask": [False] * len(data["time"]["values"])})]:
            with self.subTest(label=label):
                self.compare(data, options, f"domain:{label}")
        for product in PRODUCTS:
            with self.subTest(product=product["id"]):
                self.compare(real_input(product), {"sparse": True, "propagate_errors": True}, f"{product['id']}:sparse-propagated")

    def test_invalid_and_unsupported_options_reject(self):
        base = real_input(PRODUCTS[1], 256)
        for options in ({"windows": 0}, {"bins": 0}, {"timescale": 0}, {"sigma": 0}, {"niters": 0},
                        {"degree": -1}, {"cadence_mask": [True]}, {"additional_design_matrix": [[1.]]},
                        {"random_seed": -1}, {"random_seed": 2 ** 32}, {"unrecognized": True}):
            with self.subTest(options=options):
                result = invoke(base, options)
                self.assertEqual(result["status"], "error", result)
                EVIDENCE.append({"label": "invalid-options", "options": options, "status": "rust-rejects", "rustError": result["error"]})

    def test_nonfinite_source_inputs_reject(self):
        import copy
        base = real_input(PRODUCTS[1], 256)
        for field in ("time", "flux", "fluxError"):
            data = copy.deepcopy(base)
            data[field]["values"][15] = None
            result = invoke(data, {})
            self.assertEqual(result["status"], "error", result)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with self.assertRaises(ValueError):
                    lc = lk.LightCurve(time=numeric(data["time"]), flux=numeric(data["flux"]) * u.electron / u.s,
                                       flux_err=numeric(data["fluxError"]) * u.electron / u.s,
                                       centroid_col=numeric(data["centroidCol"]), centroid_row=numeric(data["centroidRow"]), time_format="bkjd")
                    lk.correctors.SFFCorrector(lc)
            EVIDENCE.append({"label": f"nonfinite:{field}", "status": "both-reject", "rustError": result["error"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--binary", type=Path, default=BINARY)
    args, rest = parser.parse_known_args()
    BINARY = args.binary.resolve()
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True)
    started = datetime.now(timezone.utc).isoformat()
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report and result.wasSuccessful():
        report = {"schemaVersion": 1, "startedAt": started, "completedAt": datetime.now(timezone.utc).isoformat(),
                  "environment": {"platform": platform.platform(), "python": platform.python_version(), "lightkurve": lk.__version__,
                                  "astropy": astropy.__version__, "numpy": np.__version__,
                                  "threads": {name: os.environ[name] for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}},
                  "scope": "SFF corrected flux/error arrays over pinned finite SAP and centroid arrays plus independent synthetic curves; parameter options per case; explicit native-accelerate feature for seeded propagated-error equality",
                  "providerVersions": sorted({case["providerVersion"] for case in EVIDENCE if "providerVersion" in case}),
                  "counts": {status: sum(case.get("status") == status for case in EVIDENCE) for status in sorted({case.get("status", "unknown") for case in EVIDENCE})},
                  "selection": "All finite TIME/SAP_FLUX/SAP_FLUX_ERR/MOM_CENTR1/MOM_CENTR2 with positive SAP_FLUX_ERR; stable time order; evenly spaced selection only where case input count is bounded; full cases not subsampled",
                  "sources": [{"id": p["id"], "url": p["url"], "sha256": digest(acquire(CACHE, p, False)[0])} for p in PRODUCTS],
                  "rustSourceSha256": digest(BENCHMARK_DIR / "rust-provider/src/ops/sff.rs"),
                  "sharedSources": {str(path.relative_to(ROOT)): digest(path) for path in sorted((ROOT / "crates/astro-numerics/src").rglob("*.rs"))},
                  "workspaceCargoLockSha256": digest(ROOT / "Cargo.lock"),
                  "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True).stdout.strip(),
                  "seed": 20261202,
                  "scopeLimits": ["No portable DGESDD seeded-basis equivalence claim; explicit native-accelerate feature required for seeded propagated-error equality", "No unseeded RNG-state equivalence claim", "Source-centroid NaN upstream bug is a separately tested robust extension", "Provider serializes flux/errors, not full corrector diagnostics or browser lineage", "No WASM/worker integration claim"],
                  "testSourceSha256": digest(Path(__file__)), "rustBinarySha256": digest(BINARY), "cases": EVIDENCE}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
