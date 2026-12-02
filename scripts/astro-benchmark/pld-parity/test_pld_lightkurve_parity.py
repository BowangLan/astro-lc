"""Independent fresh-Lightkurve oracle for native Rust PLD; no reference recordings."""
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

# Match the benchmark's explicit numerical-thread policy before native imports.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import astropy
from astropy.io import fits
import lightkurve as lk
import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
from prepare_data import ROOT, acquire, digest, sample_rows, selected_fits, vector

CACHE = ROOT / ".cache/astro-benchmark/pld-parity"
PRODUCTS = [product for product in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())["products"]
            if product["id"] in {"kepler-tpf", "k2-tpf", "tess-tpf"}]
BINARY = ROOT / "target/release/astro-benchmark-rust"
EVIDENCE = []
PREPARED = {}
SOURCES = []
BACKEND = "portable"


def prepare(product, count):
    key = (product["id"], count)
    if key in PREPARED:
        return PREPARED[key]
    path, source = acquire(CACHE, product, download=False, reuse_parity=True)
    if not any(item["id"] == source["id"] for item in SOURCES):
        SOURCES.append({key: source[key] for key in ("id", "url", "sha256")})
    rows = sample_rows(path, count, "pixels")
    selected = CACHE / "inputs" / f"{product['id']}-{count}.fits"
    selected_fits(path, selected, rows)
    tpf = lk.read(selected, quality_bitmask="none")
    shape = tpf.flux.shape
    data = {"id": product["id"], "kind": "pixels", "mission": tpf.mission,
            "time": vector(tpf.time.value, np.float64),
            "sourceIndices": {"dtype": "uint32", "values": list(range(len(tpf.time)))},
            "pixelFrames": {"width": shape[2], "height": shape[1],
                            "values": vector(tpf.flux.value), "errors": vector(tpf.flux_err.value),
                            "cadenceRows": {"dtype": "uint32", "values": list(range(len(tpf.time)))},
                            "pipelineMask": np.asarray(tpf.pipeline_mask, dtype=bool).reshape(-1).tolist(),
                            "column": int(tpf.column), "row": int(tpf.row)}}
    PREPARED[key] = (data, tpf, rows.tolist())
    return PREPARED[key]


class PldParityTests(unittest.TestCase):
    def compare(self, product, count, label, options):
        data, tpf, rows = prepare(product, count)
        if label == "injected-outliers":
            # Independent controlled perturbation of real detector pixels; the
            # oracle reads these altered pixels and executes active clipping.
            hdus = fits.HDUList([hdu.copy() for hdu in tpf.hdu])
            hdus[1].data["FLUX"][[50, 100]] *= 3
            tpf = type(tpf)(hdus, quality_bitmask="none")
            data = json.loads(json.dumps(data, allow_nan=False))
            data["pixelFrames"]["values"] = vector(tpf.flux.value)
        options = {"random_seed": 42, **options}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps(data, allow_nan=False))
            request = {"schemaVersion": 1, "case": {"id": label, "datasetId": data["id"],
                       "operation": "correctors.pld", "options": options}, "datasetPath": str(path),
                       "warmup": 0, "samples": 1, "minSampleMs": 0, "maxBatchIterations": 1}
            result = subprocess.run([str(BINARY)], input=json.dumps(request), capture_output=True,
                                    text=True, timeout=180, check=False, cwd=ROOT)
        actual = json.loads(result.stdout)
        native_options = dict(options)
        seed = native_options.pop("random_seed")
        aperture = native_options.pop("aperturePixels", None)
        if aperture is not None:
            mask = np.zeros(tpf.flux.shape[1:], dtype=bool)
            mask.reshape(-1)[aperture] = True
        else:
            mask = None
        for name in ("pld_aperture_mask", "background_aperture_mask"):
            if isinstance(native_options.get(name), list):
                native_options[name] = np.asarray(native_options[name], dtype=bool).reshape(tpf.flux.shape[1:])
        if "cadence_mask" in native_options:
            native_options["cadence_mask"] = np.asarray(native_options["cadence_mask"], dtype=bool)
        np.random.seed(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                corrector = lk.correctors.PLDCorrector(tpf, aperture_mask=mask)
                reference = corrector.correct(**native_options)
            except (ValueError, AssertionError) as error:
                self.assertEqual(actual["status"], "error", actual)
                EVIDENCE.append({"label": f"{product['id']}:{label}", "inputRows": len(tpf.time),
                                 "options": options, "status": "both-reject", "referenceException": type(error).__name__,
                                 "rustError": actual["error"]})
                return
        self.assertEqual(actual["status"], "ok", actual)
        self.assertNotIn("validationError", actual)
        self.assertIn("+" + ("apple-accelerate-newlapack-ilp64" if BACKEND == "native-accelerate" else "portable"), actual["provider"]["version"])
        fields = actual["validationOutput"]["fields"]
        self.assertEqual(set(fields), {"flux", "fluxError"})
        matrix = corrector.dmc.X
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        input_error = np.asarray(corrector.lc.flux_err.value, dtype=float)
        weights = np.asarray(corrector.coefficients, dtype=float)
        fit = corrector.cadence_mask & ~corrector.outlier_mask
        normal = matrix[fit].T @ (matrix[fit] / input_error[fit, None] ** 2)
        normal += np.diag(1 / np.asarray(corrector.dmc.prior_sigma) ** 2)
        condition = float(np.linalg.cond(normal, np.inf))
        eps = np.finfo(float).eps
        operations = 2 * int(fit.sum()) + 8 * matrix.shape[1]
        gamma = operations * eps / (1 - operations * eps)
        magnitude = np.abs(matrix) @ np.abs(weights)
        # Conservative normal-equation roundoff envelope, bounded additionally
        # by one millionth of a single input measurement's formal uncertainty.
        # Both scales are oracle-input/model derived; no observed discrepancy
        # participates in choosing an allowed difference.
        flux_budget = np.minimum(8 * gamma * condition * (magnitude + np.abs(corrector.lc.flux.value)),
                                 input_error * 1e-6)
        # Monte Carlo model-error quantiles subtract flux-scale samples. Their
        # roundoff is governed by dot-product length and pre-subtraction scale,
        # not a percentage of the sampled uncertainty (which would hide RNG bugs).
        error_budget = 8 * (matrix.shape[1] + 8) * eps * magnitude
        strict_historical = (product["id"], label) in {
            ("kepler-tpf", "default"), ("k2-tpf", "order1-pca4")}
        metrics = {}
        for field, expected in (("flux", reference.flux.value), ("fluxError", reference.flux_err.value)):
            left = np.asarray(fields[field], dtype=float)
            self.assertEqual(left.shape, expected.shape, field)
            np.testing.assert_array_equal(np.isfinite(left), np.isfinite(expected), err_msg=field)
            finite = np.isfinite(expected)
            np.testing.assert_array_equal(left[~finite], expected[~finite], err_msg=field)
            differences = np.abs(left[finite] - expected[finite])
            exact = np.array_equal(left, expected, equal_nan=True)
            allowed = np.zeros(len(left)) if strict_historical else (flux_budget if field == "flux" else error_budget)
            matched = bool(np.all(differences <= allowed[finite]))
            metrics[field] = {"status": "exact" if exact else "within-roundoff" if matched else "mismatch",
                              "length": len(left), "maxAbsoluteDifference": float(differences.max(initial=0)),
                              "maxAllowedDifference": float(allowed.max(initial=0))}
            if not matched:
                EVIDENCE.append({"label": f"{product['id']}:{label}", "inputRows": len(tpf.time),
                                 "options": options, "fields": metrics, "status": "mismatch"})
            self.assertTrue(matched, f"{product['id']}:{label}:{field}: " + str(metrics[field]))
        EVIDENCE.append({"label": f"{product['id']}:{label}", "inputRows": len(tpf.time),
                         "sourceRowsSha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(), "options": options,
                         "inputSha256": hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                         "fields": metrics, "normalConditionInf": condition, "roundoffOperations": operations,
                         "inputErrorsSha256": hashlib.sha256(input_error.tobytes()).hexdigest(),
                         "inputTransform": "FLUX rows 50 and 100 multiplied by 3" if label == "injected-outliers" else "none",
                         "outlierCount": int(corrector.outlier_mask.sum()), "fitCadences": int(fit.sum())})
        if label == "injected-outliers":
            self.assertGreater(int(corrector.outlier_mask.sum()), 0)
            tpf.hdu.close()

    def test_parameter_interactions(self):
        cases = [
            ("default", {}),
            ("order1-pca4", {"pld_order": 1, "pca_components": 4}),
            ("order2-pca3", {"pld_order": 2, "pca_components": 3, "pld_aperture_mask": "threshold"}),
            ("order3-pca3", {"pld_order": 3, "pca_components": 3, "pld_aperture_mask": "threshold"}),
            ("no-restore", {"restore_trend": False}),
            ("sparse", {"sparse": True}),
            ("clip3-iter2", {"sigma": 3, "niters": 2}),
            ("clip2-iter7", {"sigma": 2, "niters": 7}),
            ("degree3-knots6", {"spline_degree": 3, "spline_n_knots": 6}),
            ("background-all", {"background_aperture_mask": "all", "normalize_background_pixels": False}),
            ("background-empty", {"background_aperture_mask": "empty"}),
            ("pca1", {"pca_components": 1, "pld_aperture_mask": "threshold"}),
            ("normalize-bg", {"normalize_background_pixels": True}),
            ("propagated-errors", {"propagate_errors": True}),
            ("propagated-seed0-order1", {"propagate_errors": True, "random_seed": 0, "pld_order": 1, "pca_components": 4}),
            ("propagated-sparse-seed7", {"propagate_errors": True, "random_seed": 7, "sparse": True, "restore_trend": False}),
            ("seed123", {"random_seed": 123, "pld_order": 2, "pca_components": 4, "pld_aperture_mask": "threshold"}),
        ]
        for product in PRODUCTS:
            count = 473 if product["id"] == "kepler-tpf" else 512
            for label, options in cases:
                with self.subTest(product=product["id"], label=label):
                    self.compare(product, count, label, options)

    def test_unsupported_options_and_invalid_rng_are_rejected(self):
        data, _, _ = prepare(PRODUCTS[0], 256)
        for options, message in (({"unrecognized_option": True}, "Unsupported PLD option"),
                                 ({"random_seed": -1}, "random_seed"),
                                 ({"random_seed": 2 ** 32}, "random_seed"),
                                 ({"sparse": "true"}, "sparse")):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "input.json"
                path.write_text(json.dumps(data, allow_nan=False))
                request = {"schemaVersion": 1, "case": {"id": "reject", "datasetId": data["id"],
                           "operation": "correctors.pld", "options": options}, "datasetPath": str(path),
                           "warmup": 0, "samples": 1, "minSampleMs": 0, "maxBatchIterations": 1}
                result = subprocess.run([str(BINARY)], input=json.dumps(request), capture_output=True,
                                        text=True, timeout=60, check=False, cwd=ROOT)
                actual = json.loads(result.stdout)
                self.assertEqual(actual["status"], "error")
                self.assertIn(message, actual["error"])


    def test_masks_and_cadence_counts(self):
        for product in PRODUCTS:
            data, tpf, _ = prepare(product, 256)
            source_mask = np.asarray(tpf.pipeline_mask, dtype=bool)
            aperture = np.flatnonzero(source_mask.reshape(-1)).tolist()
            cases = [
                ("source-pipeline", 256, {"aperturePixels": aperture, "pld_aperture_mask": "pipeline", "spline_n_knots": 6, "spline_degree": 3}),
                ("cadence-mask", 256, {"cadence_mask": (np.arange(len(tpf.time)) % 5 != 0).tolist(), "sigma": 3, "niters": 3, "spline_n_knots": 6, "spline_degree": 3}),
                ("injected-outliers", 512, {"sigma": 2, "niters": 5}),
                ("small-dense", 128, {"spline_n_knots": 4, "spline_degree": 3, "pca_components": 3}),
                ("small-sparse", 192, {"spline_n_knots": 5, "spline_degree": 3, "pca_components": 4, "sparse": True}),
                ("full-curve", 100000, {"spline_n_knots": 12, "spline_degree": 3, "pld_order": 1, "pca_components": 3}),
            ]
            for label, count, options in cases:
                with self.subTest(product=product["id"], label=label):
                    self.compare(product, count, label, options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--backend", choices=("portable", "native-accelerate"), default="portable")
    args, rest = parser.parse_known_args()
    BINARY = args.binary.resolve()
    BACKEND = args.backend
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True, reuse_parity=True)
    started = datetime.now(timezone.utc).isoformat()
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report:
        report = {"schemaVersion": 1, "startedAt": started, "completedAt": datetime.now(timezone.utc).isoformat(),
                  "scope": "Native Rust PLD corrected flux and error arrays; finite pinned selected Kepler/K2/TESS pixel inputs; parameter interactions specified per case",
                  "passed": result.wasSuccessful(), "backend": BACKEND,
                  "acceptance": {"historicalBenchmarkCases": "exact", "flux": "min(8*gamma_(2n+8k)*cond_inf(normal)*(abs(X)@abs(coeff)+abs(raw)),input_error*1e-6)",
                                 "fluxError": "8*(k+8)*eps*(abs(X)@abs(coeff)); no statistical/percentage tolerance"},
                  "environment": {"platform": platform.platform(), "python": platform.python_version(), "lightkurve": lk.__version__, "astropy": astropy.__version__, "numpy": np.__version__,
                                  "threads": {name: os.environ[name] for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}},
                  "sources": SOURCES, "selection": "prepare_data.sample_rows pixels: finite TIME and any finite nonzero FLUX pixel; stable ascending TIME; evenly spaced selection up to requested rows; all quality flags retained",
                  "rustBinarySha256": digest(BINARY),
                  "cargoLockSha256": digest(ROOT / "Cargo.lock"),
                  "linkedLibraries": subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True).stdout.splitlines()[1:] if BACKEND == "native-accelerate" else [],
                  "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True).stdout.strip(), "testSourceSha256": digest(Path(__file__)),
                  "rustSourceSha256": digest(BENCHMARK_DIR / "rust-provider/src/ops/pld.rs"),
                  "numericalSources": {str(path.relative_to(ROOT)): digest(path) for path in sorted((ROOT / "crates/astro-numerics/src").rglob("*.rs"))},
                  "cases": EVIDENCE}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for _, tpf, _ in PREPARED.values():
        tpf.hdu.close()
    sys.exit(0 if result.wasSuccessful() else 1)
