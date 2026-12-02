"""Fresh Lightkurve differential tests of the standalone Rust transit workflow.

Acquisition is explicit (--download), outside every timed request. No recorded
reference output or Python translation is used by the production provider.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
import warnings
from datetime import UTC, datetime
from pathlib import Path

import astropy
import lightkurve as lk
import numpy as np
import scipy
from astropy.io import fits

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
sys.path.insert(0, str(BENCHMARK_DIR / "flatten-parity"))
from benchmark_cases import PI_MENSAE_OPTIONS, PI_MENSAE_VALIDATION
from pi_mensae_dataset import prepare_pi_mensae_dataset
from prepare_data import ROOT, acquire, digest, vector
from test_flatten_lightkurve_parity import coefficient_error, observe_reference
from transit_reference import native_transit_columns, run_native_transit

CACHE = ROOT / ".cache/astro-benchmark/operation-parity"
BINARY = Path(
    os.environ.get(
        "ASTRO_TRANSIT_BINARY", str(ROOT / "target/release/astro-benchmark-rust")
    )
)
TRACE_BINARY = Path(
    os.environ.get(
        "ASTRO_FLATTEN_TRACE_BINARY",
        str(
            ROOT
            / ".cache/flatten-parity-trace-target/release/astro-flatten-parity-trace"
        ),
    )
)
PRODUCTS = [
    p
    for p in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())[
        "products"
    ]
    if p["id"] in {"kepler-lc", "k2-lc", "tess-lc"}
]
EVIDENCE, EXTENSIONS = [], []
RTOL, ATOL = 1e-11, 1e-12


def invoke(data, options):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.json"
        path.write_text(json.dumps(data, allow_nan=False))
        request = {
            "schemaVersion": 1,
            "case": {
                "id": "transit-held-out",
                "datasetId": data["id"],
                "operation": "workflow.transit",
                "options": options,
            },
            "datasetPath": str(path),
            "warmup": 0,
            "samples": 1,
            "minSampleMs": 0,
            "maxBatchIterations": 1,
        }
        result = subprocess.run(
            [str(BINARY)],
            input=json.dumps(request),
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
            cwd=ROOT,
        )
    response = json.loads(result.stdout)
    if result.returncode and response.get("status") != "error":
        result.check_returncode()
    return response


def dataset(time, flux, error, source=None):
    data = {
        "schemaVersion": 1,
        "id": "held-out",
        "kind": "lightcurve",
        "time": vector(time),
        "flux": vector(flux),
        "sourceIndices": vector(
            np.arange(len(time), dtype=np.uint32) * 3 + 17
            if source is None
            else source,
            np.uint32,
        ),
    }
    if error is not None:
        data["fluxError"] = vector(error)
    return data


def values(value):
    return np.asarray(getattr(value, "value", value), dtype=float).reshape(-1)


def options_for(time, window=101, **changes):
    options = {
        "windowLength": window,
        "excludeTimeRanges": [],
        "outlierSigma": 6.0,
        "period": 2.713,
        "epoch": float(time[0]),
        "binSize": 0.04,
    }
    options.update(changes)
    return options


class LightkurveTransitParityTests(unittest.TestCase):
    def compare(self, data, options, label, require_active_clipping=False):
        # The public provider explicitly promotes exact represented source values
        # to float64 before computation; compare that same contract in Lightkurve.
        time, flux = values(data["time"]["values"]), values(data["flux"]["values"])
        error = values(data["fluxError"]["values"]) if "fluxError" in data else None
        source = np.asarray(data["sourceIndices"]["values"], dtype=np.uint32)
        curve = lk.LightCurve(
            time=time,
            flux=flux,
            flux_err=error,
            time_format=data.get("timeMetadata", {}).get("format", "bkjd"),
        )
        curve["source_index"] = source
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", lk.LightkurveWarning)
            reference = run_native_transit(curve, options)
            expected = {
                name: values(value)
                for name, value in native_transit_columns(reference).items()
            }
        response = invoke(data, options)
        self.assertEqual(response["status"], "ok", response)
        self.assertNotIn("validationError", response)
        actual = {
            name: values(value)
            for name, value in response["validationOutput"]["fields"].items()
        }
        self.assertEqual(len(actual), 27)
        self.assertEqual(set(actual), set(expected))

        # For window1001 the existing flatten suite derives a coefficient
        # operator error independently from output discrepancies. Require exact
        # live fit memberships here before propagating that bound downstream.
        coeff_bound = (
            coefficient_error(options["windowLength"], 2)
            if options["windowLength"] > 301
            else 0.0
        )
        flux_extra, error_extra = np.zeros(len(time)), np.zeros(len(time))
        iterations_compared = 0
        if coeff_bound:
            flat, trend, native_trace, amplification = observe_reference(
                time, flux, error, {"window_length": options["windowLength"]}
            )
            np.testing.assert_array_equal(flat.flux.value, expected["flattened.flux"])
            traced = subprocess.run(
                [str(TRACE_BINARY)],
                input=json.dumps(
                    {
                        "dataset": data,
                        "options": {"windowLength": options["windowLength"]},
                    },
                    allow_nan=False,
                ),
                text=True,
                capture_output=True,
                check=True,
                timeout=120,
                cwd=ROOT,
            )
            traced = json.loads(traced.stdout)
            self.assertEqual(traced["status"], "ok", traced)
            rust_trace = traced["trace"]["iterations"]
            self.assertTrue(rust_trace)
            self.assertLessEqual(len(rust_trace), len(native_trace))
            for i, native_iteration in enumerate(native_trace):
                self.assertEqual(
                    rust_trace[min(i, len(rust_trace) - 1)], native_iteration
                )
            iterations_compared = len(native_trace)
            for name in ("flux", "fluxError"):
                np.testing.assert_array_equal(
                    values(traced["fields"][name]), actual[f"flattened.{name}"]
                )
            trend_bound = (
                coeff_bound
                * float(np.nanmax(np.abs(flux)))
                * amplification[len(rust_trace) - 1]
            )
            denominator = np.abs(trend.flux.value)
            self.assertTrue(np.all(denominator > trend_bound))
            # Difference of reciprocals, using |trendRust| >= |trendNative|-B.
            reciprocal_bound = trend_bound / (denominator * (denominator - trend_bound))
            flux_extra = np.abs(flux) * reciprocal_bound
            if error is not None:
                error_extra = np.abs(error) * reciprocal_bound

        row_for_source = {int(source_id): row for row, source_id in enumerate(source)}
        budgets = {}
        for stage in ("flattened", "masked", "clipped", "folded"):
            ids = expected[f"{stage}.sourceIndices"].astype(np.uint32)
            rows = np.array([row_for_source[int(i)] for i in ids], dtype=int)
            budgets[f"{stage}.flux"] = flux_extra[rows]
            budgets[f"{stage}.fluxError"] = error_extra[rows]
            # Every owned stage must retain the measurement/source association.
            np.testing.assert_array_equal(actual[f"{stage}.sourceIndices"], ids)
            original = (
                expected["folded.originalTime"]
                if stage == "folded"
                else expected[f"{stage}.time"]
            )
            np.testing.assert_array_equal(original, time[rows])
        # Propagate through the *native actual* bin membership, never assuming
        # conservation: upstream may omit tiny-gap or final-edge cadences.
        members = expected["binned.memberSourceIndices"].astype(np.uint32)
        offsets = expected["binned.memberOffsets"].astype(int)
        binned_flux, binned_error = [], []
        finite_errors = np.isfinite(expected["folded.fluxError"]).any()
        for start, end in itertools.pairwise(offsets):
            rows = np.array(
                [row_for_source[int(i)] for i in members[start:end]], dtype=int
            )
            finite_flux = np.isfinite(expected["flattened.flux"][rows])
            binned_flux.append(
                float(np.sum(flux_extra[rows][finite_flux]))
                / max(int(finite_flux.sum()), 1)
            )
            if finite_errors:
                good = np.isfinite(expected["flattened.fluxError"][rows])
                perturbation = error_extra[rows][good]
            else:
                good = finite_flux
                perturbation = flux_extra[rows][good]
            # RMS errors and centered population scatter are Euclidean
            # 1-Lipschitz maps before division by sqrt(finite member count).
            binned_error.append(
                float(np.linalg.norm(perturbation)) / np.sqrt(max(int(good.sum()), 1))
            )
        budgets["binned.flux"], budgets["binned.fluxError"] = (
            np.asarray(binned_flux),
            np.asarray(binned_error),
        )

        fields = {}
        for name, right in expected.items():
            left = actual[name]
            self.assertEqual(left.shape, right.shape, name)
            if name not in budgets:
                np.testing.assert_array_equal(left, right, err_msg=name)
                fields[name] = {"status": "exact", "length": len(left)}
                continue
            for predicate in (np.isnan, np.isposinf, np.isneginf):
                np.testing.assert_array_equal(
                    predicate(left), predicate(right), err_msg=name
                )
            finite = np.isfinite(right)
            delta = np.abs(left[finite] - right[finite])
            strict = ATOL + RTOL * np.abs(right[finite])
            allowed = strict + budgets[name][finite]
            self.assertTrue(
                np.all(delta <= allowed),
                f"{label} {name}: max residual/bound={np.max(delta / allowed, initial=0)}",
            )
            fields[name] = {
                "status": "within-derived-budget",
                "length": len(left),
                "maxAbsDifference": float(delta.max(initial=0)),
                "maxAllowedAbsoluteDifference": float(allowed.max(initial=0)),
                "maxScaledDifference": float(np.max(delta / allowed, initial=0)),
                "strictBudgetExceededCount": int(np.sum(delta > strict)),
            }
        native_masked, native_clipped = reference["masked"], reference["clipped"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            one_iteration = native_masked.remove_outliers(
                sigma=options["outlierSigma"], maxiters=1
            )
        later_rejections = len(one_iteration) - len(native_clipped)
        if require_active_clipping:
            self.assertLess(
                len(native_clipped), np.isfinite(native_masked.flux.value).sum()
            )
        # The output count map must agree with owned stage arrays, independently
        # of numerical comparisons above.
        for name, stage in (
            ("flattenedSamples", "flattened"),
            ("maskedSamples", "masked"),
            ("clippedSamples", "clipped"),
            ("foldedSamples", "folded"),
        ):
            self.assertEqual(response["output"][name], len(expected[f"{stage}.time"]))
        self.assertEqual(response["output"]["bins"], len(expected["binned.time"]))
        entry = {
            "label": label,
            "inputRows": len(time),
            "inputSha256": hashlib.sha256(
                json.dumps(
                    {
                        key: data[key]
                        for key in ("time", "flux", "fluxError", "sourceIndices")
                        if key in data
                    },
                    sort_keys=True,
                    allow_nan=False,
                ).encode()
            ).hexdigest(),
            "options": options,
            "provider": response["provider"],
            "coefficientOperatorL1Error": coeff_bound,
            "flattenFitIterationsCompared": iterations_compared,
            "removedFiniteOutliers": int(
                np.isfinite(native_masked.flux.value).sum() - len(native_clipped)
            ),
            "removedAfterFirstClipIteration": later_rejections,
            "binnedMemberCount": len(members),
            "fields": fields,
        }
        EVIDENCE.append(entry)
        return actual, reference

    def test_full_kepler_k2_tess_sap_pdc(self):
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                table = hdul[1].data
                rows = np.flatnonzero(np.isfinite(table["TIME"]))
                rows = rows[np.argsort(table["TIME"][rows], kind="stable")]
                time = np.asarray(table["TIME"][rows], dtype=float)
                for column in ("SAP_FLUX", "PDCSAP_FLUX"):
                    for window, sigma, period, width in (
                        (31, 3.0, 0.713, 0.01),
                        (101, 6.0, 6.27, 0.1),
                        (1001, 5.0, 2.713, 0.03),
                    ):
                        ranges = [
                            [float(time[0]), float(time[1])],
                            [
                                float(time[len(time) // 3]),
                                float(time[len(time) // 3 + 3]),
                            ],
                            [
                                float(time[len(time) // 3 + 2]),
                                float(time[len(time) // 3 + 5]),
                            ],
                            [float(time[-1]), float(time[-1])],
                        ]
                        options = options_for(
                            time,
                            window,
                            excludeTimeRanges=ranges,
                            outlierSigma=sigma,
                            period=period,
                            epoch=float(time[0] - 0.173),
                            binSize=width,
                        )
                        for supplied_errors in (True, False):
                            with self.subTest(
                                product=product["id"],
                                column=column,
                                options=options,
                                errors=supplied_errors,
                            ):
                                self.compare(
                                    dataset(
                                        time,
                                        table[column][rows],
                                        table[column + "_ERR"][rows]
                                        if supplied_errors
                                        else None,
                                    ),
                                    options,
                                    f"{product['id']}:{column}:errors={supplied_errors}",
                                )

    def test_source_bound_pi_mensae_tutorial(self):
        data, native = prepare_pi_mensae_dataset()
        # Keep the historical tutorial options and benchmark policy immutable.
        self.assertEqual(
            PI_MENSAE_VALIDATION["fieldTolerances"]["flattened.flux"], {"atol": 5e-8}
        )
        self.assertEqual(data["provenance"]["selection"]["fluxColumn"], "PDCSAP_FLUX")
        self.assertEqual(len(native), len(data["time"]["values"]))
        self.compare(data, dict(PI_MENSAE_OPTIONS), "pi-mensae-pdc-sector1")

    def test_seeded_ranges_missingness_periods_and_epochs(self):
        rng = np.random.default_rng(20261205)
        for case in range(60):
            n = 300 + case
            time = (
                np.cumsum(rng.uniform(0.01, 0.03, n))
                + [-10.0, 0.0, 1300.0, 2457000.0][case % 4]
            )
            if case % 2:
                time[n // 2 :] += 1.5
            flux = 1.0 + 0.015 * np.sin(np.arange(n) / 60.0) + rng.normal(0.0, 0.001, n)
            flux[15] += 0.2
            flux[55:58] -= 0.02
            if case % 3 == 0:
                flux[22] = np.nan
            error = None if case % 4 == 0 else rng.uniform(0.0005, 0.002, n)
            if error is not None and case % 3 == 0:
                error[30] = np.nan
            if error is not None and case % 7 == 0:
                error[:] = np.nan
            ranges = (
                []
                if case % 5 == 0
                else [
                    [float(time[0]), float(time[1])],
                    [float(time[70]), float(time[80])],
                    [float(time[75]), float(time[85])],
                    [float(time[100]), float(time[100])],
                    [float(time[-1]), float(time[-1])],
                ]
            )
            options = options_for(
                time,
                [31, 101, 301, 1001][case % 4],
                excludeTimeRanges=ranges,
                outlierSigma=[2.0, 3.0, 5.0, 6.0][case % 4],
                period=[0.0713, 0.5, 2.713, 27.0][case % 4],
                epoch=float(time[0] + [-0.27, 0.0, 0.013, 100.0][case % 4]),
                binSize=[0.003, 0.04, 0.125, 0.3][case % 4],
            )
            with self.subTest(case=case):
                self.compare(
                    dataset(
                        time,
                        flux,
                        error,
                        rng.permutation(np.arange(n, dtype=np.uint32) * 7 + 19),
                    ),
                    options,
                    f"seeded:{case}",
                    require_active_clipping=True,
                )
        self.assertTrue(
            any(
                case["removedAfterFirstClipIteration"] > 0
                for case in EVIDENCE
                if case["label"].startswith("seeded:")
            ),
            "Iterative rejection coverage is mandatory",
        )

    def test_duplicate_times_fold_ties_and_boundary_bins(self):
        # Repeated native timestamps have identical measurements. The flatten
        # contract for unequal repeated-time anchors remains excluded.
        for origin in (-10.0, 0.0, 1300.0):
            for width in (0.03, 0.125, 0.2, 5 / 1440):
                time = origin + np.arange(240.0) * width
                time[80] = time[79]
                flux = 1.0 + 0.001 * np.sin(np.arange(len(time)) / 30.0)
                flux[80] = flux[79]
                options = options_for(
                    time,
                    31,
                    outlierSigma=10.0,
                    period=width * 17.123,
                    epoch=origin,
                    binSize=width,
                )
                with self.subTest(origin=origin, width=width):
                    self.compare(
                        dataset(time, flux, np.full(len(time), 0.001)),
                        options,
                        f"duplicate-boundary:{origin}:{width}",
                    )
        # Exact binary phases create large stable tie groups; a wide bin avoids
        # Astropy's separately documented repeated interior-boundary rejection.
        for period in (0.5, 2.0, 8.0):
            time = np.arange(240.0) * 0.125
            flux = 1.0 + 0.001 * np.sin(np.arange(len(time)) / 30.0)
            self.compare(
                dataset(time, flux, None),
                options_for(time, 31, period=period, epoch=0.25, binSize=period),
                f"stable-fold-ties:{period}",
            )

    def test_known_upstream_duplicate_interior_boundary_rejections(self):
        for origin, width in (
            (-10.0, 0.03),
            (-10.0, 0.125),
            (0.0, 0.03),
            (0.0, 0.125),
            (0.0, 5 / 1440),
            (1300.0, 0.03),
            (1300.0, 0.125),
        ):
            time = origin + np.arange(240.0) * width
            time[80] = time[79]
            flux = 1.0 + 0.001 * np.sin(np.arange(len(time)) / 30.0)
            flux[80] = flux[79]
            data = dataset(time, flux, np.full(len(time), 0.001))
            options = options_for(
                time,
                31,
                outlierSigma=10.0,
                period=width * 17,
                epoch=origin,
                binSize=width,
            )
            curve = lk.LightCurve(
                time=time,
                flux=flux,
                flux_err=np.full(len(time), 0.001),
                time_format="bkjd",
            )
            curve["source_index"] = data["sourceIndices"]["values"]
            with (
                self.subTest(origin=origin, width=width),
                self.assertRaises(ValueError),
            ):
                run_native_transit(curve, options)
            response = invoke(data, options)
            self.assertEqual(response["status"], "ok", response)
            fields = response["validationOutput"]["fields"]
            self.assertEqual(len(fields), 27)
            self.assertEqual(
                sum(fields["binned.counts"]), len(fields["binned.memberSourceIndices"])
            )
            self.assertEqual(
                fields["binned.memberOffsets"][-1],
                len(fields["binned.memberSourceIndices"]),
            )
            self.assertTrue(
                set(fields["binned.memberSourceIndices"]).issubset(
                    fields["folded.sourceIndices"]
                )
            )
            EXTENSIONS.append(
                {
                    "label": "duplicate-interior-boundary",
                    "origin": origin,
                    "width": width,
                    "native": "raises-shape-mismatch",
                    "rust": "deterministic-owned-membership",
                }
            )

    def test_empty_outputs_and_validation_extensions(self):
        time = np.arange(50.0) / 48
        data = dataset(time, 1.0 + 0.001 * np.sin(time), np.full(len(time), 0.001))
        options = options_for(
            time, 31, excludeTimeRanges=[[float(time[0]), float(time[-1])]]
        )
        curve = lk.LightCurve(
            time=time, flux=values(data["flux"]["values"]), time_format="bkjd"
        )
        curve["source_index"] = data["sourceIndices"]["values"]
        with warnings.catch_warnings(), self.assertRaises((ValueError, IndexError)):
            warnings.simplefilter("ignore", RuntimeWarning)
            run_native_transit(curve, options)
        response = invoke(data, options)
        self.assertEqual(response["status"], "ok", response)
        fields = response["validationOutput"]["fields"]
        self.assertEqual(len(fields), 27)
        for stage in ("masked", "clipped", "folded"):
            for name in ("time", "flux", "fluxError", "sourceIndices"):
                self.assertEqual(fields[f"{stage}.{name}"], [])
        for name in ("time", "flux", "fluxError", "counts", "memberSourceIndices"):
            self.assertEqual(fields[f"binned.{name}"], [])
        self.assertEqual(fields["folded.originalTime"], [])
        self.assertEqual(fields["binned.memberOffsets"], [0.0])
        self.assertEqual(fields["binned.binStart"], [0.0])
        self.assertEqual(fields["binned.binSize"], [options["binSize"]])
        self.assertEqual(fields["period"], [options["period"]])
        self.assertEqual(fields["epoch"], [options["epoch"]])
        EXTENSIONS.append(
            {
                "label": "all-excluded",
                "native": "raises-on-empty-clipping",
                "rust": "deterministic-empty-owned-stages",
            }
        )
        edge_flux = 2.0 + np.random.default_rng(42).normal(0.0, 0.01, len(time))
        edge_data = dataset(time, edge_flux, None)
        for label, changes, retained in (
            ("all-clipped", {"outlierSigma": 1e-8}, 0),
            (
                "singleton-after-exclusions",
                {"excludeTimeRanges": [[float(time[1]), float(time[-1])]]},
                1,
            ),
        ):
            options = options_for(time, 31, **changes)
            curve = lk.LightCurve(time=time, flux=edge_flux, time_format="bkjd")
            curve["source_index"] = edge_data["sourceIndices"]["values"]
            with self.subTest(label=label), self.assertRaises((ValueError, IndexError)):
                run_native_transit(curve, options)
            response = invoke(edge_data, options)
            self.assertEqual(response["status"], "ok", response)
            fields = response["validationOutput"]["fields"]
            self.assertEqual(len(fields), 27)
            for stage in ("clipped", "folded"):
                for name in ("time", "flux", "fluxError", "sourceIndices"):
                    self.assertEqual(len(fields[f"{stage}.{name}"]), retained)
            self.assertEqual(fields["binned.counts"], [1.0] if retained else [])
            self.assertEqual(
                fields["binned.memberOffsets"], [0.0, 1.0] if retained else [0.0]
            )
            self.assertEqual(
                fields["binned.memberSourceIndices"], [17.0] if retained else []
            )
            if retained:
                self.assertEqual(fields["folded.originalTime"], [0.0])
                self.assertEqual(fields["folded.sourceIndices"], [17.0])
                self.assertEqual(fields["binned.time"], [options["binSize"] / 2])
            EXTENSIONS.append(
                {
                    "label": label,
                    "native": "raises-empty-or-zero-span-bin",
                    "rust": "deterministic-owned-stages",
                    "retainedRows": retained,
                }
            )
        for change in (
            {"excludeTimeRanges": [[1.0, 0.0]]},
            {"outlierSigma": 0.0},
            {"period": 0.0},
            {"binSize": 0.0},
            {"windowLength": 2},
        ):
            options = options_for(time, 31, **change)
            self.assertEqual(invoke(data, options)["status"], "error")
            EXTENSIONS.append(
                {"label": "invalid-options", "options": options, "rust": "rejected"}
            )
        options = {
            "windowLength": 31,
            "excludeTimeRanges": [],
            "outlierSigma": 6.0,
            "period": 2.0,
            "epoch": 0.0,
            "binSize": 0.1,
        }
        empty = dataset([], [], None)
        native_empty = lk.LightCurve(time=[], flux=[], time_format="bkjd")
        native_empty["source_index"] = []
        with warnings.catch_warnings(), self.assertRaises((ValueError, IndexError)):
            warnings.simplefilter("ignore", RuntimeWarning)
            run_native_transit(native_empty, options)
        response = invoke(empty, options)
        self.assertEqual(response["status"], "ok", response)
        self.assertEqual(len(response["validationOutput"]["fields"]), 27)
        for name, value in response["validationOutput"]["fields"].items():
            if name not in (
                "period",
                "epoch",
                "binned.binStart",
                "binned.binSize",
                "binned.memberOffsets",
            ):
                self.assertEqual(value, [], name)
        EXTENSIONS.append(
            {
                "label": "empty-input",
                "native": "raises",
                "rust": "deterministic-empty-owned-stages",
            }
        )
        self.assertEqual(
            invoke(dataset(time, np.full(len(time), np.nan), None), options)["status"],
            "error",
        )
        EXTENSIONS.append(
            {
                "label": "all-nan-flatten-input",
                "inputRows": len(time),
                "rust": "rejected",
            }
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--binary", type=Path)
    args, rest = parser.parse_known_args()
    if args.binary:
        BINARY = args.binary.resolve()
    started = datetime.now(UTC).isoformat()
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True)
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report and result.wasSuccessful():
        data, _ = prepare_pi_mensae_dataset()
        paths = [
            BENCHMARK_DIR / f"rust-provider/src/ops/{op}.rs"
            for op in ("transit", "flatten")
        ]
        paths += [
            ROOT / "crates/astro-lightcurve/src" / name
            for name in ("transit.rs", "fold_input.rs", "bin.rs")
        ]
        paths += [
            ROOT / "crates/astro-numerics/src/summation.rs",
            BENCHMARK_DIR / "transit_reference.py",
            BENCHMARK_DIR / "flatten-parity/test_flatten_lightkurve_parity.py",
            BENCHMARK_DIR / "pi_mensae_dataset.py",
            BENCHMARK_DIR / "rust-provider/src/protocol.rs",
            BENCHMARK_DIR / "rust-provider/src/main.rs",
            BENCHMARK_DIR / "rust-provider/src/ops/mod.rs",
            BENCHMARK_DIR / "flatten-parity/trace-provider/src/main.rs",
        ]
        report = {
            "schemaVersion": 1,
            "startedAt": started,
            "completedAt": datetime.now(UTC).isoformat(),
            "scope": "workflow.transit known-period default flatten -> inclusive exclusions -> five-iteration symmetric clipping -> centered day fold -> equal-duration native grouping; all 27 owned stage fields",
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "lightkurve": lk.__version__,
                "astropy": astropy.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
            "sources": [
                {
                    "id": p["id"],
                    "filename": p["filename"],
                    "url": p["url"],
                    "sha256": digest(acquire(CACHE, p, download=False)[0]),
                }
                for p in PRODUCTS
            ]
            + data["provenance"]["sources"],
            "selection": "All finite TIME rows stable ascending, full SAP/PDC/errors, no subsampling/quality mask; Pi Mensae uses pinned qualityBitmask17087 + finite PDCSAP flux, sourceIndices address finite-TIME observation rows; exact represented measurements promoted to float64",
            "tolerances": {
                "strictRtol": RTOL,
                "strictAtol": ATOL,
                "newDomainBudget": "window1001 coefficient-operator L1 distance * input amplitude * live interpolation absolute-weight sum, propagated by reciprocal identity; selected by exact source IDs; bin mean and RMS/scatter Euclidean bounds",
            },
            "historicalPiMensaeValidation": PI_MENSAE_VALIDATION,
            "excluded": [
                "unknown-period/search recovery",
                "arbitrary flatten options beyond windowLength",
                "unequal duplicate-time trend anchors",
                "singleton/zero-span native bin rejection",
                "nonfinite timestamps/infinite flux/zero or nonfinite trends",
                "UTC/leap-second transformations",
                "native float32 intermediate arithmetic",
                "metadata replication",
                "WASM/browser integration (separate gate)",
            ],
            "seed": 20261205,
            "sourceHashes": {str(p.relative_to(ROOT)): digest(p) for p in paths},
            "testSourceSha256": digest(Path(__file__)),
            "rustBinarySha256": digest(BINARY),
            "traceBinarySha256": digest(TRACE_BINARY),
            "traceCargoLockSha256": digest(
                BENCHMARK_DIR / "flatten-parity/trace-provider/Cargo.lock"
            ),
            "cargoLockSha256": digest(ROOT / "Cargo.lock"),
            "pythonLockSha256": digest(ROOT / "apps/api/uv.lock"),
            "rustc": subprocess.run(
                ["rustc", "--version"], text=True, capture_output=True, check=True
            ).stdout.strip(),
            "cases": EVIDENCE,
            "robustExtensionsAndValidation": EXTENSIONS,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
