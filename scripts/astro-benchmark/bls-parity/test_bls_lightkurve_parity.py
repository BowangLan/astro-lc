"""Held-out native Rust BLS comparisons against fresh Lightkurve, never recordings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import astropy
import lightkurve as lk
import numpy as np
import scipy
from astropy.io import fits

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
from prepare_data import ROOT, acquire, vector

CACHE = ROOT / ".cache/astro-benchmark/operation-parity"
PRODUCTS = [
    p
    for p in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())[
        "products"
    ]
    if p["id"] in {"kepler-lc", "k2-lc", "tess-lc"}
]


BACKEND = "portable"
EVIDENCE = []
REJECTIONS = []
BINARY = Path(
    os.environ.get("ASTRO_BLS_BINARY", ROOT / "target/release/astro-benchmark-rust")
)


def dataset(time, flux, errors=None, dtype="float64"):
    data = {
        "id": "held-out",
        "kind": "lightcurve",
        "time": vector(time),
        "flux": vector(flux, dtype),
        "sourceIndices": {"dtype": "uint32", "values": list(range(len(time)))},
    }
    if errors is not None:
        data["fluxError"] = vector(errors, dtype)
    return data


def invoke(data, options, operation="periodogram.bls"):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.json"
        path.write_text(json.dumps(data, allow_nan=False))
        request = {
            "schemaVersion": 1,
            "case": {
                "id": "held-out",
                "datasetId": "held-out",
                "operation": operation,
                "options": options,
            },
            "datasetPath": str(path),
            "warmup": 0,
            "samples": 1,
            "minSampleMs": 0,
            "maxBatchIterations": 1,
        }
        run = subprocess.run(
            [str(BINARY.resolve())],
            input=json.dumps(request),
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
            cwd=ROOT,
        )
    response = json.loads(run.stdout)
    suffix = '+portable' if BACKEND == 'portable' else '+apple-accelerate-newlapack-ilp64'
    if not response['provider']['version'].endswith(suffix):
        raise AssertionError(f"Requested backend {BACKEND}, received response.provider={response['provider']}")
    return response


def period_grid(time, durations, options):
    # This is the public Studio grid contract, intentionally not Astropy's
    # autoperiod defaults (different bounds and rounded rather than floored count).
    span = float(time[-1] - time[0])
    gaps = np.diff(time)
    cadence = np.median(gaps[gaps > 0])
    minimum = options.get("minimumPeriod", max(4 * cadence, max(durations) + cadence))
    maximum = options.get("maximumPeriod", span / 3)
    step = options["frequencyFactor"] * min(durations) / span**2
    count = 1 + int(np.floor((1 / minimum - 1 / maximum) / step))
    return 1 / (1 / minimum - step * np.arange(count, dtype=float))


class LightkurveBlsParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if lk.__version__ != "2.6.0" or astropy.__version__ != "8.0.3":
            raise RuntimeError(
                "This receipt requires pinned Lightkurve 2.6.0 / Astropy 8.0.3"
            )

    def compare(
        self,
        time,
        flux,
        errors,
        durations,
        trials,
        label,
        overrides=None,
        dtype="float64",
    ):
        time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
        minimum, maximum = 0.5, max(0.75, min(10.0, (time[-1] - time[0]) / 2))
        span = float(time[-1] - time[0])
        data = dataset(time, flux, errors, dtype)
        options = {
            "minimumPeriod": minimum,
            "maximumPeriod": maximum,
            "frequencyFactor": 1.0,
            "durations": durations,
            "flatten": False,
        }
        options.update(overrides or {})
        options = {k: v for k, v in options.items() if v is not None}
        if not overrides or "frequencyFactor" not in overrides:
            gaps = np.diff(time)
            cadence = np.median(gaps[gaps > 0])
            lower = options.get(
                "minimumPeriod", max(4 * cadence, max(durations) + cadence)
            )
            upper = options.get("maximumPeriod", span / 3)
            options["frequencyFactor"] = (
                ((1 / lower - 1 / upper) / (trials - 0.5)) * span**2 / min(durations)
            )
        periods = period_grid(time, durations, options)
        response = invoke(data, options)
        self.assertEqual(response["status"], "ok", response)
        self.assertNotIn("validationError", response)
        actual = response["validationOutput"]["fields"]
        self.assertEqual(set(actual), {"period", "power", "duration", "transitTime"})
        # Rust follows Studio's all-or-none weight fallback; compare against the
        # equivalent actual native API inputs rather than native invalid weights.
        native_errors = (
            errors
            if errors is not None
            and np.all(np.isfinite(errors) & (np.asarray(errors) > 0))
            else None
        )
        reference = lk.LightCurve(
            time=time, flux=flux, flux_err=native_errors, time_format="bkjd"
        ).to_periodogram(method="bls", period=periods, duration=durations)
        defined = np.isfinite(reference.power.value)
        for field, expected in {
            "period": reference.period.value,
            "power": reference.power.value,
            "duration": reference.duration.value,
            "transitTime": reference.transit_time.value,
        }.items():
            # Keep benchmark BLS's zero-tolerance policy. Check every trial, not
            # merely the peak, which could conceal a wrong search surface.
            left = np.asarray(actual[field], dtype=float)
            if field in {"duration", "transitTime"}:
                # Astropy _impl.pyx allocates np.empty_like; bls.c writes these
                # only after a valid fit. Comparing no-fit metadata would read
                # uninitialized memory, not an algorithm result.
                np.testing.assert_array_equal(
                    left[defined], expected[defined], err_msg=field
                )
                np.testing.assert_array_equal(
                    left[~defined],
                    0.0 if field == "duration" else time[0],
                    err_msg=field,
                )
            else:
                np.testing.assert_array_equal(left, expected, err_msg=field)

        EVIDENCE.append(
            {
                "label": label,
                "inputRows": len(time),
                "inputSha256": hashlib.sha256(
                    json.dumps(data, sort_keys=True, allow_nan=False).encode()
                ).hexdigest(),
                "options": options,
                "trialCount": len(periods),
                "undefinedReferenceMetadataTrials": np.flatnonzero(~defined).tolist(),
                "fields": {
                    field: {
                        "length": len(actual[field]),
                        "compared": int(defined.sum())
                        if field in {"duration", "transitTime"}
                        else len(periods),
                        "status": "exact",
                    }
                    for field in actual
                },
            }
        )

    def test_full_mission_curves(self):
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                table = hdul[1].data
                for column in ("SAP_FLUX", "PDCSAP_FLUX"):
                    rows = np.flatnonzero(
                        np.isfinite(table["TIME"])
                        & np.isfinite(table[column])
                        & np.isfinite(table[column + "_ERR"])
                        & (table[column + "_ERR"] > 0)
                    )
                    rows = rows[np.argsort(table["TIME"][rows], kind="stable")]
                    for durations, trials in (
                        ([0.05], 31),
                        ([0.05, 0.1, 0.2], 127),
                        ([0.1, 0.2], 257),
                    ):
                        for weighted in (False, True):
                            with self.subTest(
                                product=product["id"],
                                column=column,
                                durations=durations,
                                trials=trials,
                                weighted=weighted,
                            ):
                                self.compare(
                                    table["TIME"][rows],
                                    table[column][rows],
                                    np.asarray(
                                        table[column + "_ERR"][rows], dtype=float
                                    )
                                    if weighted
                                    else None,
                                    durations,
                                    trials,
                                    f"{product['id']}:{column}:weighted={weighted}",
                                )

    def test_minimal_and_regular_sampling(self):
        for n in (5, 6, 8, 64):
            time = np.linspace(0.0, 4.0, n)
            flux = 1.0 + 0.01 * np.sin(time * 3.0)
            for weighted in (False, True):
                with self.subTest(n=n, weighted=weighted):
                    self.compare(
                        time,
                        flux,
                        np.full(n, 0.001) if weighted else None,
                        [0.05, 0.1],
                        9,
                        f"regular:{n}:weighted={weighted}",
                    )

    def test_seeded_transits_noise_gaps_duplicates_and_odd_even_lengths(self):
        rng = np.random.default_rng(20261202)
        for case in range(48):
            n = 200 + case
            time = np.sort(rng.uniform(0, 27, n)) + [0.0, 1300.0, 2450.0][case % 3]
            time[20] = time[19]
            time[100:] += 2
            period = [1.7, 3.2, 6.27][case % 3]
            flux = rng.normal(1.0, 0.001, n)
            if case % 4:
                flux[((time - time[0]) % period) < 0.12] -= 0.01
            errors = rng.uniform(0.0005, 0.002, n) if case % 2 else None
            with self.subTest(case=case):
                self.compare(
                    time,
                    flux,
                    errors,
                    [0.05, 0.1, 0.2],
                    [2, 3, 7, 8, 9, 31, 127, 257][case % 8],
                    f"seeded:{case}",
                )

    def test_bounds_defaults_duration_order_remainders_and_float32(self):
        rng = np.random.default_rng(71)
        time = np.sort(rng.uniform(0, 30, 241))
        flux = 1 + rng.normal(0, 0.001, len(time))
        flux[((time - 0.31) % 2.7) < 0.16] -= 0.02
        for overrides in (
            {"flatten": None},
            {"minimumPeriod": None},
            {"maximumPeriod": None},
            {"minimumPeriod": None, "maximumPeriod": None},
            {"minimumPeriod": 0.27, "maximumPeriod": 0.7},
            {"minimumPeriod": 6.0, "maximumPeriod": 15.0},
        ):
            self.compare(
                time,
                flux,
                None,
                [0.05, 0.13, 0.05],
                19,
                f"bounds:{overrides}",
                overrides,
            )
        # Exactly all SIMD batch/remainder routes and input quantization.
        for trials in range(2, 18):
            self.compare(
                time, flux, None, [0.13, 0.05, 0.2], trials, f"remainder:{trials}"
            )
        self.compare(
            time,
            flux.astype(np.float32).astype(float),
            np.full(len(time), np.float32(0.001), dtype=float),
            [0.05, 0.1],
            17,
            "float32-promoted",
            dtype="float32",
        )
        self.compare(
            time,
            flux,
            np.zeros(len(time)),
            [0.05, 0.1],
            17,
            "zero-errors-use-unweighted",
        )
        self.compare(
            time - 2450000.0, flux, None, [0.05, 0.1], 17, "negative-time-origin"
        )
        boundary_time = np.arange(401, dtype=float) * 0.005
        boundary_flux = 1 + 0.001 * np.sin(boundary_time * 20)
        boundary_flux[np.arange(401) % 41 < 3] -= 0.02
        for origin in (0.0, 1300.0, 2450000.0):
            self.compare(
                boundary_time + origin,
                boundary_flux,
                None,
                [0.005, 0.01],
                17,
                f"exact-phase-bin-boundaries:origin={origin}",
                {"minimumPeriod": 0.125, "maximumPeriod": 1.0},
            )

    def test_flatten_preprocessing_and_identical_prepared_core(self):
        rng = np.random.default_rng(818)
        inputs = []
        time = np.linspace(0, 20, 701)
        flux = (1 + 0.02 * np.sin(time / 7)) * (1 + rng.normal(0, 0.0003, len(time)))
        flux[((time - 0.24) % 2.31) < 0.13] -= 0.02
        for window in (3, 51, 101, 301, 1001):
            for weighted in (False, True):
                inputs.append(
                    (
                        f"synthetic:window={window}:weighted={weighted}",
                        time,
                        flux,
                        rng.uniform(0.0003, 0.001, len(time)) if weighted else None,
                        window,
                    )
                )
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                table = hdul[1].data
                rows = np.flatnonzero(
                    np.isfinite(table["TIME"])
                    & np.isfinite(table["PDCSAP_FLUX"])
                    & np.isfinite(table["PDCSAP_FLUX_ERR"])
                    & (table["PDCSAP_FLUX_ERR"] > 0)
                )
                rows = rows[np.argsort(table["TIME"][rows], kind="stable")]
                inputs.append(
                    (
                        product["id"],
                        np.asarray(table["TIME"][rows], float),
                        np.asarray(table["PDCSAP_FLUX"][rows], float),
                        np.asarray(table["PDCSAP_FLUX_ERR"][rows], float),
                        101,
                    )
                )
        for label, time, flux, errors, window in inputs:
            with self.subTest(label=label):
                data = dataset(time, flux, errors)
                options = {
                    "durations": [0.05, 0.1, 0.2],
                    "minimumPeriod": 0.5,
                    "maximumPeriod": min(10.0, (time[-1] - time[0]) / 2),
                    "frequencyFactor": 100.0,
                    "flatten": True,
                    "windowLength": window,
                }
                # Hold search size fixed independently of sample baseline.
                options["frequencyFactor"] = (
                    ((2 - 1 / options["maximumPeriod"]) / 31)
                    * (time[-1] - time[0]) ** 2
                    / 0.05
                )
                prepared_response = invoke(
                    data, {"windowLength": window}, "lightcurve.flatten"
                )
                self.assertEqual(prepared_response["status"], "ok", prepared_response)
                prepared = prepared_response["validationOutput"]["fields"]
                rust_flux = np.asarray(prepared["flux"], float)
                rust_errors = (
                    np.asarray(prepared["fluxError"], float)
                    if errors is not None
                    else None
                )
                native = lk.LightCurve(
                    time=time, flux=flux, flux_err=errors, time_format="bkjd"
                ).flatten(window_length=window)
                for field, actual, expected in (
                    ("flux", rust_flux, native.flux.value),
                    ("fluxError", rust_errors, native.flux_err.value),
                ):
                    if actual is not None:
                        np.testing.assert_allclose(
                            actual, expected, rtol=1e-11, atol=1e-12, err_msg=field
                        )
                integrated = invoke(data, options)
                self.assertEqual(integrated["status"], "ok", integrated)
                direct_options = dict(options, flatten=False)
                direct = invoke(dataset(time, rust_flux, rust_errors), direct_options)
                self.assertEqual(direct["status"], "ok", direct)
                self.assertEqual(
                    integrated["validationOutput"]["fields"],
                    direct["validationOutput"]["fields"],
                )
                # Core proof uses identical prepared arrays, with no numerical budget.
                self.compare(
                    time,
                    rust_flux,
                    rust_errors,
                    options["durations"],
                    32,
                    f"prepared-core:{label}",
                    direct_options,
                )
                periods = period_grid(time, options["durations"], options)
                reference = native.to_periodogram(
                    method="bls", period=periods, duration=options["durations"]
                )
                fields = integrated["validationOutput"]["fields"]
                defined = np.isfinite(reference.power.value)
                np.testing.assert_array_equal(
                    np.asarray(fields["period"], float), reference.period.value
                )
                candidate_mismatches = {}
                for field, expected in (
                    ("duration", reference.duration.value),
                    ("transitTime", reference.transit_time.value),
                ):
                    actual = np.asarray(fields[field], float)
                    differing = np.flatnonzero(defined & (actual != expected))
                    candidate_mismatches[field] = [
                        {
                            "trial": int(i),
                            "rust": float(actual[i]),
                            "lightkurve": float(expected[i]),
                        }
                        for i in differing
                    ]
                    if window != 3 or BACKEND == "native-accelerate":
                        np.testing.assert_array_equal(
                            actual[defined],
                            expected[defined],
                            err_msg=f"candidate changed: {label}:{field}",
                        )
                if window == 3 and BACKEND == "native-accelerate":
                    np.testing.assert_array_equal(rust_flux, native.flux.value)
                    if errors is not None:
                        np.testing.assert_array_equal(rust_errors, native.flux_err.value)
                    np.testing.assert_array_equal(np.asarray(fields["power"], float), reference.power.value)
                if window == 3 and errors is None and BACKEND == "portable":
                    self.assertTrue(
                        candidate_mismatches["transitTime"],
                        "identity-filter counterexample must stay observable",
                    )
                actual_power = np.asarray(fields["power"], float)
                np.testing.assert_array_equal(np.isfinite(actual_power), defined)
                # Uniform candidate-score perturbation envelope. With |dy|<=delta,
                # |dw/w|<=epsilon, each weighted group mean changes by at most
                # delta+2Y*epsilon/(1-epsilon). Max over candidate scores preserves
                # this same bound. Discrete winning metadata remains exact above.
                delta = float(np.max(np.abs(rust_flux - native.flux.value)))
                centered = native.flux.value - np.median(native.flux.value)
                y = float(np.max(np.abs(centered)))
                if errors is None:
                    weight_sum, epsilon = len(time), 0.0
                else:
                    ref_weights = 1 / native.flux_err.value**2
                    rust_weights = 1 / rust_errors**2
                    weight_sum = float(np.sum(ref_weights))
                    epsilon = float(np.max(np.abs(rust_weights / ref_weights - 1)))
                self.assertLess(epsilon, 1)
                depth_delta = 2 * delta + 4 * y * epsilon / (1 - epsilon)
                bound = (
                    0.5
                    * weight_sum
                    * (
                        epsilon * (2 * y + depth_delta) ** 2
                        + depth_delta * (4 * y + depth_delta)
                    )
                )
                allowance = (
                    bound + 1e-12 + 1e-11 * np.abs(reference.power.value[defined])
                )
                differences = np.abs(
                    actual_power[defined] - reference.power.value[defined]
                )
                self.assertTrue(
                    np.all(differences <= allowance),
                    (label, np.max(differences), bound),
                )
                EVIDENCE.append(
                    {
                        "label": f"flatten-integrated:{label}",
                        "inputRows": len(time),
                        "inputSha256": hashlib.sha256(
                            json.dumps(data, sort_keys=True, allow_nan=False).encode()
                        ).hexdigest(),
                        "options": options,
                        "trialCount": len(periods),
                        "preparedCore": "exact on identical Rust-flattened arrays; separate case",
                        "flattenFluxMaxAbsDifference": delta,
                        "weightRelativePerturbation": epsilon,
                        "powerAnalyticalAbsoluteBound": bound,
                        "candidateDifferences": candidate_mismatches,
                        "pipelineClassification": (
                            "native-identity-filter-exact" if BACKEND == "native-accelerate"
                            else "identity-filter-roundoff-counterexample"
                        ) if window == 3 else "numerical-power-exact-candidates",
                        "fields": {
                            "period": {"status": "exact"},
                            "duration": {"status": "exact-defined-fits"},
                            "transitTime": {
                                "status": "counterexample-disclosed"
                                if candidate_mismatches["transitTime"]
                                else "exact-defined-fits"
                            },
                            "power": {
                                "status": "exact" if window == 3 and BACKEND == "native-accelerate" else "analytical-preprocessing-bound",
                                "maxAbsDifference": float(np.max(differences)),
                            },
                        },
                    }
                )

    def test_invalid_and_unsupported_requests_rejected(self):
        time = np.linspace(0, 20, 201)
        flux = 1 + 0.01 * np.sin(time)
        options = {
            "durations": [0.05, 0.1],
            "minimumPeriod": 0.5,
            "maximumPeriod": 5.0,
            "frequencyFactor": 100.0,
            "flatten": False,
        }
        invalid = [
            {"durations": []},
            {"durations": [0]},
            {"durations": [-1]},
            {"durations": "x"},
            {"durations": [0.5]},
            {"durations": [0.05, 1.0]},
            {"durations": [1e-17]},
            {"minimumPeriod": 0},
            {"minimumPeriod": "1"},
            {"maximumPeriod": None},
            {"maximumPeriod": 0.4},
            {"frequencyFactor": 0},
            {"frequencyFactor": "1"},
            {"frequencyFactor": 1e20},
            {"frequencyFactor": 1e-10},
            {"frequencyFactor": 1e-300},
            {"flatten": "false"},
            {"windowLength": 2},
            {"windowLength": 3.5},
            {"objective": "snr"},
            {"method": "slow"},
            {"oversample": 20},
            {"period": [1, 2]},
            {"excludeTimeRanges": []},
            {"outlierSigma": 3},
            {"polyorder": 1},
        ]
        for change in invalid:
            response = invoke(dataset(time, flux), options | change)
            self.assertEqual(response["status"], "error", (change, response))
            REJECTIONS.append({"options": options | change, "error": response["error"]})
        for label, t, f, e in (
            ("too-few", time[:4], flux[:4], None),
            ("constant", time, np.ones(len(time)), None),
            ("zero-span", np.zeros(len(time)), flux, None),
            ("descending", time[::-1], flux, None),
            ("tiny-errors", time, flux, np.full(len(time), 1e-200)),
            ("nonfinite-time", np.r_[np.nan, time[1:]], flux, None),
            ("nonfinite-flux", time, np.r_[np.nan, flux[1:]], None),
            ("mismatched-flux", time, flux[:-1], None),
            ("mismatched-errors", time, flux, np.ones(len(time) - 1)),
        ):
            response = invoke(dataset(t, f, e), options)
            self.assertEqual(response["status"], "error", (label, response))
            REJECTIONS.append({"label": label, "error": response["error"]})
        nofit_time = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
        nofit_flux = np.array([1.0, 1.1, 0.9, 1.0, 1.0])
        nofit_options = options | {
            "maximumPeriod": 1.0,
            "frequencyFactor": 20.0,
            "durations": [0.05],
        }
        reference = lk.LightCurve(
            time=nofit_time, flux=nofit_flux, time_format="bkjd"
        ).to_periodogram(method="bls", period=[0.5, 1.0], duration=[0.05])
        np.testing.assert_array_equal(reference.power.value, [-np.inf, -np.inf])
        response = invoke(dataset(nofit_time, nofit_flux), nofit_options)
        self.assertEqual(response["status"], "error", response)
        self.assertIn("No finite positive-power", response["error"])
        REJECTIONS.append(
            {
                "label": "all-no-fit",
                "options": nofit_options,
                "referencePower": ["-Infinity", "-Infinity"],
                "error": response["error"],
            }
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--backend", choices=("portable", "native-accelerate"), default="portable")
    started = datetime.now(UTC).isoformat()
    args, rest = parser.parse_known_args()
    BACKEND = args.backend
    if args.binary:
        BINARY = args.binary
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True)
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report and result.wasSuccessful():
        from prepare_data import digest

        sources = [
            {
                "id": product["id"],
                "filename": product["filename"],
                "url": product["url"],
                "sha256": digest(acquire(CACHE, product, download=False)[0]),
            }
            for product in PRODUCTS
        ]
        report = {
            "schemaVersion": 1,
            "startedAt": started,
            "completedAt": datetime.now(UTC).isoformat(),
            "scope": "periodogram.bls; fast likelihood; oversample=10; Studio inverse-frequency grid and defaults; float32 promoted to float64; flatten=false exact and flatten=true explicitly bounded with exact prepared-array core checks",
            "acceptance": {
                "core": "Every period/power exact; duration/transitTime exact on finite-power fits; no-fit Rust duration=0 and transitTime=dataset.time[0] asserted",
                "preprocessing": "LightCurve.flatten then to_periodogram; strict flatten 1e-11/1e-12; exact discrete candidate metadata; portable identity-window counterexample explicitly disclosed; native identity-window pipeline all four fields exact; analytical perturbation bound for other power; separate identical-prepared-array BLS exact",
            },
            "exclusions": [
                "Unsupported options rejected; no explicit periods, objective, method, oversample, masks, outlier or time-range selection",
                "Astropy no-fit duration/transit_time allocated uninitialized; never compared",
                "Scalar/non-aarch64 implementation not executed by an aarch64 receipt; trial remainder paths do execute",
                "Native float32 filtering contract excluded; represented float32 values explicitly promoted",
            ],
            "backend": BACKEND,
            "nativeSavgolAbi": "apple-accelerate-newlapack-lp64" if BACKEND == "native-accelerate" else None,
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "lightkurve": lk.__version__,
                "astropy": astropy.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
            "sources": sources,
            "seed": 20261202,
            "selection": "All finite TIME/selected flux/error rows with positive error; stable ascending TIME; no quality mask or subsampling; SAP_FLUX and PDCSAP_FLUX promoted to float64",
            "rustBinarySha256": digest(BINARY),
            "rustBinary": str(
                BINARY.relative_to(ROOT)
                if BINARY.is_absolute() and BINARY.is_relative_to(ROOT)
                else BINARY
            ),
            "cargoLockSha256": digest(ROOT / "Cargo.lock"),
            "nativeSavgolSourceSha256": digest(ROOT / "crates/astro-numerics/src/native_savgol.rs"),
            "testSourceSha256": digest(Path(__file__)),
            "rustSources": {
                str(path.relative_to(ROOT)): digest(path)
                for path in sorted((BENCHMARK_DIR / "rust-provider/src").rglob("*.rs"))
            },
            "rustc": subprocess.run(
                ["rustc", "--version"], text=True, capture_output=True, check=True
            ).stdout.strip(),
            "cases": EVIDENCE,
            "rejections": REJECTIONS,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
