"""Fresh standalone Rust equal-weight amplitude spectra versus pinned Lightkurve."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from astropy.io import fits

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
from prepare_data import ROOT, acquire, digest, vector

CACHE = ROOT / ".cache/astro-benchmark/operation-parity"
PRODUCTS = [
    p
    for p in json.loads((ROOT / "scripts/lightkurve-parity/products.json").read_text())[
        "products"
    ]
    if p["id"] in {"kepler-lc", "k2-lc", "tess-lc"}
]
BINARY = Path(
    os.environ.get("ASTRO_LS_BINARY", ROOT / "target/release/astro-benchmark-rust")
)
EVIDENCE, REJECTIONS = [], []
RTOL, ATOL = 1e-12, 1e-13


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


def invoke(data, options, operation="periodogram.lomb-scargle"):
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
            timeout=90,
            cwd=ROOT,
        )
    return json.loads(run.stdout)


def grid(time, options):
    span = float(time[-1] - time[0])
    gaps = np.diff(time)
    minimum = options.get("minimumPeriod", 2 * np.median(gaps[gaps > 0]))
    maximum = options.get("maximumPeriod", span / 3)
    step = options["frequencyFactor"] / (5 * span)
    count = 1 + int(np.floor((1 / minimum - 1 / maximum) / step))
    return 1 / (1 / minimum - step * np.arange(count, dtype=float))


def oracle(time, flux, periods):
    # No flux_err: Lightkurve's LS amplitude contract always uses equal weights.
    return lk.LightCurve(time=time, flux=flux, time_format="bkjd").to_periodogram(
        method="lombscargle",
        period=periods[::-1],
        normalization="amplitude",
        ls_method="fast",
    )


def gram_eigenvalues(time, periods):
    from astropy.timeseries.periodograms.lombscargle.implementations.utils import (
        trig_sum,
    )

    frequencies = 1 / periods[::-1]
    kw = {
        "f0": frequencies[0],
        "df": frequencies[1] - frequencies[0],
        "N": len(frequencies),
        "algorithm": "lra",
    }
    w = np.ones(len(time)) / len(time)
    S, C = trig_sum(time, w, **kw)
    S2, C2 = trig_sum(time, w, freq_factor=2, **kw)
    a = 0.5 * (1 + C2) - C * C
    b = 0.5 * (1 - C2) - S * S
    c = 0.5 * S2 - S * C
    return (0.5 * (a + b - np.hypot(a - b, 2 * c)))[::-1]


def amplitude_roundoff_budget(time, flux, periods, expected):
    # Independent coefficient bound |J_m(a)| <= exp(a^2/4)*(a/2)^m/m!,
    # |T_p| <= 1, with worst-case a=pi/4 and rank14. Include the omitted
    # p/q coefficient tail; the beyond80 remainder is bounded geometrically.
    a = math.pi / 4

    def jb(m):
        return math.exp(a * a / 4) * (a / 2) ** abs(m) / math.factorial(abs(m))

    total = tail = 0.0
    for p in range(80):
        for q in range(80):
            if (p + q) % 2:
                continue
            coefficient = (
                4
                * jb((p + q) // 2)
                * jb((q - p) // 2)
                * (0.5 if p == 0 else 1)
                * (0.5 if q == 0 else 1)
            )
            total += coefficient
            if p >= 14 or q >= 14:
                tail += coefficient
    tail += 32 * math.exp(a * a / 2 + 2 * a) * (a / 2) ** 40 / math.factorial(40)
    # Standard gamma_k accumulation bound, allowing sample scatter, the
    # 14x14 coefficient contraction, Chebyshev recurrences and FFT butterflies.
    u = np.finfo(float).eps / 2
    n = len(time)
    stages = math.ceil(math.log2(max(n, len(periods))))
    operations = n + 14 * 14 + 32 * stages + 128
    gamma = operations * u / (1 - operations * u)
    eta = 2 * (tail + total * gamma)
    # Two independently rounded centered means; no observed output difference
    # enters this bound. It is intentionally conservative for a large DC offset.
    mean_error = 2 * (n + 2) * u / (1 - (n + 2) * u) * float(np.mean(abs(flux)))
    centered = float(np.mean(abs(flux - np.mean(flux))))
    b_error = np.sqrt(2) * (eta * centered + mean_error * (1 + eta))
    matrix_error = 8 * eta
    lam = gram_eigenvalues(time, periods)
    if np.any(lam <= matrix_error):
        raise AssertionError(
            "Input Gram matrix too singular for this analytical certificate"
        )
    bound = np.sqrt(2) * b_error / np.sqrt(lam - matrix_error) + abs(expected) * (
        1 / np.sqrt(1 - matrix_error / lam) - 1
    )
    cap = 0.001 * float(np.std(flux))
    if np.max(bound) > cap:
        raise AssertionError(
            f"Analytical bound {np.max(bound)} exceeds independent 0.1% variability cap {cap}"
        )
    return bound, {
        "coefficientTailBound": tail,
        "coefficientAbsoluteSumBound": total,
        "momentAbsoluteRoundoffBound": eta,
        "meanAbsoluteRoundoffBound": mean_error,
        "minimumGramEigenvalue": float(np.min(lam)),
        "scientificAbsoluteCap": cap,
        "maxAnalyticalAbsoluteBound": float(np.max(bound)),
    }


def build_frequency_wrapper():
    directory = ROOT / ".cache/lomb-scargle-helper"
    directory.mkdir(parents=True, exist_ok=True)
    probe = invoke(
        dataset(np.arange(20) * 0.1, 1 + 0.01 * np.sin(np.arange(20))),
        {"minimumPeriod": 0.1, "maximumPeriod": 0.5, "frequencyFactor": 1.0},
    )
    native = "+apple-accelerate" in probe["provider"]["version"]
    manifest = f'''[package]
name = "astro-ls-frequency-wrapper"
version = "0.0.0"
edition = "2021"
[workspace]
[[bin]]
name = "astro-ls-frequency-wrapper"
path = "{Path(__file__).with_name("frequency_grid_wrapper.rs")}"
[features]
native-accelerate = ["astro-numerics/native-accelerate"]
[dependencies]
astro-lightcurve = {{ path = "{ROOT}/crates/astro-lightcurve" }}
astro-numerics = {{ path = "{ROOT}/crates/astro-numerics" }}
serde = {{ version = "=1.0.229", features = ["derive"] }}
serde_json = {{ version = "=1.0.154", features = ["float_roundtrip"] }}
'''
    (directory / "Cargo.toml").write_text(manifest)
    target = ROOT / (
        ".cache/lomb-scargle-helper-native-target"
        if native
        else ".cache/lomb-scargle-helper-target"
    )
    command = [
        "cargo",
        "build",
        "--offline",
        "--quiet",
        "--release",
        "--manifest-path",
        str(directory / "Cargo.toml"),
        "--target-dir",
        str(target),
    ]
    if native:
        command.extend(["--features", "native-accelerate"])
    subprocess.run(command, check=True, cwd=ROOT, capture_output=True, text=True)
    return target / "release/astro-ls-frequency-wrapper", native


class LightkurveLombScargleParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (lk.__version__, astropy.__version__) != ("2.6.0", "8.0.3"):
            raise RuntimeError("Pinned Lightkurve 2.6.0 / Astropy 8.0.3 required")
        cls.helper_binary, cls.native_backend = build_frequency_wrapper()

    def compare(
        self,
        time,
        flux,
        label,
        trials=127,
        overrides=None,
        errors=None,
        dtype="float64",
        strict_singular_regression=False,
    ):
        time = np.asarray(time, dtype=float)
        flux = np.asarray(
            flux, dtype=np.float32 if dtype == "float32" else float
        ).astype(float)
        options = {
            "minimumPeriod": 0.51,
            "maximumPeriod": min(8.0, (time[-1] - time[0]) / 2),
            "frequencyFactor": 1.0,
            "flatten": False,
        }
        options.update(overrides or {})
        options = {k: v for k, v in options.items() if v is not None}
        if not overrides or "frequencyFactor" not in overrides:
            gaps = np.diff(time)
            lo = options.get("minimumPeriod", 2 * np.median(gaps[gaps > 0]))
            hi = options.get("maximumPeriod", (time[-1] - time[0]) / 3)
            options["frequencyFactor"] = (
                (1 / lo - 1 / hi) * (5 * (time[-1] - time[0])) / (trials - 0.5)
            )
        periods = grid(time, options)
        data = dataset(time, flux, errors, dtype)
        result = invoke(data, options)
        self.assertEqual(result["status"], "ok", (label, result))
        actual = result["validationOutput"]["fields"]
        reference = oracle(time, flux, periods)
        np.testing.assert_array_equal(actual["period"], periods, err_msg=label)
        expected = reference.power.value[::-1]
        left = np.asarray(actual["power"])
        strict_passed = bool(
            np.all(abs(left - expected) <= ATOL + RTOL * abs(expected))
        )
        if strict_singular_regression:
            self.assertTrue(
                strict_passed,
                "Exact-Nyquist regression must retain the unchanged strict policy on both backends",
            )
        if strict_singular_regression and strict_passed:
            budget = {
                "certificateStatus": "strict-policy-pass",
                "minimumGramEigenvalue": float(np.min(gram_eigenvalues(time, periods))),
            }
        else:
            bound, budget = amplitude_roundoff_budget(time, flux, periods, expected)
            np.testing.assert_array_less(
                abs(left - expected),
                bound + ATOL + RTOL * abs(expected),
                err_msg=label,
            )
        certified = True
        EVIDENCE.append(
            {
                "label": label,
                "inputRows": len(time),
                "inputSha256": hashlib.sha256(
                    json.dumps(data, sort_keys=True, allow_nan=False).encode()
                ).hexdigest(),
                "options": options,
                "dtype": dtype,
                "trialCount": len(periods),
                "fields": {
                    "period": {"status": "exact", "length": len(periods)},
                    "power": {
                        "rtol": RTOL,
                        "atol": ATOL,
                        "maxAbsDifference": float(np.max(abs(left - expected))),
                        "length": len(periods),
                    },
                },
                "strictLegacyPolicyPassed": strict_passed,
                "parityCertified": certified,
                "classification": "exact-nyquist-strict-regression"
                if strict_singular_regression
                else "certified-core",
                "roundoffBudget": budget,
                "peakIndexRust": int(np.argmax(left)),
                "peakIndexNative": int(np.argmax(expected)),
            }
        )
        return data, options, actual

    def test_full_mission_curves(self):
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                table = hdul[1].data
                for column in ("SAP_FLUX", "PDCSAP_FLUX"):
                    rows = np.flatnonzero(
                        np.isfinite(table["TIME"]) & np.isfinite(table[column])
                    )
                    rows = rows[np.argsort(table["TIME"][rows], kind="stable")]
                    t, y = (
                        np.array(table["TIME"][rows], dtype=float),
                        np.array(table[column][rows], dtype=float),
                    )
                    for n in (31, 1024):
                        self.compare(t, y, f"{product['id']}-{column}-{n}", n)
                    self.compare(
                        t,
                        y,
                        f"{product['id']}-{column}-defaults",
                        overrides={
                            "minimumPeriod": None,
                            "maximumPeriod": None,
                            "frequencyFactor": 20.0,
                        },
                    )

    def test_synthetic(self):
        rng = np.random.default_rng(20261202)
        for n in (
            5,
            6,
            7,
            8,
            9,
            12,
            16,
            18,
            24,
            27,
            36,
            48,
            54,
            64,
            81,
            108,
            128,
            216,
            256,
            513,
            1024,
        ):
            t = np.sort(rng.uniform(0, 24, n))
            t[0], t[-1] = 0, 24
            y = 1 + 0.03 * np.sin(2 * np.pi * t / 2.7) + rng.normal(0, 0.002, n)
            for trials in (2, 3, 17, 127, 257):
                self.compare(t, y, f"irregular-n{n}-grid{trials}", trials)
        t = np.arange(512) * 0.05
        y = (
            1
            + 0.02 * np.sin(2 * np.pi * t / 2.7)
            + 0.005 * np.cos(2 * np.pi * t / 1.2)
            + rng.normal(0, 0.001, len(t))
        )
        for origin in (-10000.0, 0.0, 2457000.0):
            self.compare(t + origin, y, f"time-origin-{origin}", 513)
        for scale, offset in ((1e-6, 0.0), (1.0, 1e6), (1e6, 0.0), (-2.0, 0.0)):
            self.compare(
                t, scale * y + offset, f"flux-scale-{scale}-offset-{offset}", 257
            )
        self.compare(t, y, "promoted-float32", dtype="float32")
        self.compare(t, y, "errors-ignored", errors=np.linspace(0.001, 2, len(t)))
        self.compare(t, y, "zero-errors-ignored", errors=np.zeros(len(t)))
        self.compare(t, y, "nonfinite-errors-ignored", errors=np.full(len(t), np.nan))
        self.compare(
            t + np.linspace(0, 0.003, len(t)) ** 2,
            y,
            "frontend-default-grid",
            overrides={
                "minimumPeriod": None,
                "maximumPeriod": None,
                "frequencyFactor": 1.0,
            },
        )
        self.compare(
            t,
            y,
            "uniform-default-exact-nyquist-counterexample",
            overrides={
                "minimumPeriod": None,
                "maximumPeriod": None,
                "frequencyFactor": 1.0,
            },
            strict_singular_regression=True,
        )
        duplicated = np.repeat(t[::2], 2)
        self.compare(duplicated, y, "duplicate-times", 257)
        keep = (t < 8) | (t > 15)
        self.compare(t[keep], y[keep], "large-gap", 257)
        self.compare(t, rng.normal(size=len(t)), "noise-only", 257)
        self.compare(
            t, y, "valid-unused-durations", overrides={"durations": [0.1, 0.2]}
        )

    def test_historical_policy(self):
        from benchmark_cases import period_options
        from prepare_data import sample_rows

        product = next(p for p in PRODUCTS if p["id"] == "tess-lc")
        path, _ = acquire(CACHE, product, download=False)
        rows = sample_rows(path, 4096, "lightcurve")
        with fits.open(path, memmap=False) as hdul:
            t = np.array(hdul[1].data["TIME"][rows], float)
            y = np.array(hdul[1].data["SAP_FLUX"][rows], float)
        options = period_options(dataset(t, y), "lomb-scargle", 1024)
        self.compare(t, y, "historical-tess-grid1024-strict", 1024, options)
        self.assertTrue(EVIDENCE[-1]["strictLegacyPolicyPassed"])

    def test_explicit_frequency_helper(self):
        rng = np.random.default_rng(123)
        for n in (5, 64, 256):
            t = np.sort(rng.uniform(0, 20, n)) + 1300
            y = 0.01 * np.sin(t * 3) + rng.normal(0, 0.001, n)
            for count in (2, 17, 128, 635):
                f = 0.02 + 0.007 * np.arange(count)
                payload = {
                    "time": t.tolist(),
                    "flux": y.tolist(),
                    "frequency": f.tolist(),
                }
                result = json.loads(
                    subprocess.run(
                        [str(self.helper_binary)],
                        input=json.dumps(payload),
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout
                )
                self.assertNotIn("error", result)
                native = (
                    lk.LightCurve(time=t, flux=y, time_format="bkjd")
                    .to_periodogram(
                        method="lombscargle",
                        frequency=f,
                        normalization="amplitude",
                        ls_method="fast",
                    )
                    .power.value
                )
                np.testing.assert_allclose(
                    result["power"], native, rtol=RTOL, atol=ATOL
                )
                EVIDENCE.append(
                    {
                        "label": f"explicit-frequency-n{n}-grid{count}",
                        "inputRows": n,
                        "trialCount": count,
                        "inputSha256": hashlib.sha256(
                            json.dumps(payload, sort_keys=True).encode()
                        ).hexdigest(),
                        "classification": "shared-production-helper",
                        "parityCertified": True,
                        "powerMaxAbsDifference": float(
                            np.max(abs(result["power"] - native))
                        ),
                    }
                )
        valid = {
            "time": [0.0, 1.0, 2.0, 3.0, 4.0],
            "flux": [1.0, 2.0, 1.0, 2.0, 1.0],
            "frequency": [0.1, 0.2, 0.3],
        }
        cases = {
            "zero-frequency": {"frequency": [0.0, 0.1, 0.2]},
            "near-zero-singularity": {"frequency": [1e-300, 2e-300, 3e-300]},
            "tiny-irregular-frequency": {"frequency": [1e-20, 2e-20, 4e-20]},
            "irregular-frequency": {"frequency": [0.1, 0.2, 0.4]},
            "unsorted-time": {"time": [0.0, 2.0, 1.0, 3.0, 4.0]},
            "equal-time": {"time": [0.0] * 5},
            "mismatched-flux": {"flux": [1.0, 2.0]},
            "short-frequency": {"frequency": [0.1]},
            "oversized-grid": {"frequency": (0.1 + 0.001 * np.arange(75001)).tolist()},
        }
        for label, overrides in cases.items():
            result = json.loads(
                subprocess.run(
                    [str(self.helper_binary)],
                    input=json.dumps(valid | overrides),
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
            self.assertIn("error", result, label)
            REJECTIONS.append(
                {"label": "explicit-helper-" + label, "error": result["error"]}
            )

    def test_rejections(self):
        t = np.arange(100) * 0.1
        y = 1 + 0.01 * np.sin(t)
        data = dataset(t, y)
        valid = {"minimumPeriod": 0.5, "maximumPeriod": 3.0, "frequencyFactor": 2.0}
        invalid = {
            "negative-minimum": {"minimumPeriod": -1},
            "null-minimum": {"minimumPeriod": None},
            "string-minimum": {"minimumPeriod": ".5"},
            "null-maximum": {"maximumPeriod": None},
            "reversed-bounds": {"maximumPeriod": 0.4},
            "zero-factor": {"frequencyFactor": 0},
            "null-factor": {"frequencyFactor": None},
            "tiny-factor": {"frequencyFactor": 1e-300},
            "too-many-trials": {"frequencyFactor": 1e-6},
            "too-few-trials": {"frequencyFactor": 1e9},
            "string-flatten": {"flatten": "false"},
            "even-window": {"windowLength": 50},
            "small-window": {"windowLength": 1},
            "large-window": {"windowLength": 1003},
            "fractional-window": {"windowLength": 51.5},
            "null-window": {"windowLength": None},
            "empty-durations": {"durations": []},
            "null-durations": {"durations": None},
            "negative-duration": {"durations": [-0.1]},
        }
        for key, value in {
            "period": [1, 2],
            "frequency": [0.1, 0.2],
            "ls_method": "slow",
            "normalization": "psd",
            "nterms": 2,
            "fit_mean": False,
            "center_data": False,
            "mask": [False],
            "sigma": 3,
            "minimumTime": 1,
        }.items():
            invalid["unsupported-" + key] = {key: value}
        for label, overrides in invalid.items():
            response = invoke(data, valid | overrides)
            self.assertEqual(response["status"], "error", (label, response))
            REJECTIONS.append(
                {
                    "label": label,
                    "options": valid | overrides,
                    "error": response["error"],
                }
            )
        for label, mutate in (
            ("short", lambda d: d.update(dataset(t[:4], y[:4]))),
            ("constant", lambda d: d.update(dataset(t, np.ones(len(t))))),
            ("same-time", lambda d: d.update(dataset(np.zeros(len(t)), y))),
            ("unsorted", lambda d: d["time"]["values"].reverse()),
            ("nonfinite-time", lambda d: d["time"]["values"].__setitem__(3, None)),
            ("nonfinite-flux", lambda d: d["flux"]["values"].__setitem__(3, None)),
            ("mismatched-flux", lambda d: d["flux"]["values"].pop()),
            ("mismatched-source", lambda d: d["sourceIndices"]["values"].pop()),
            ("mismatched-error", lambda d: d.update(fluxError=vector(np.ones(99)))),
        ):
            d = json.loads(json.dumps(data))
            mutate(d)
            response = invoke(d, valid)
            self.assertEqual(response["status"], "error", (label, response))
            REJECTIONS.append({"label": label, "error": response["error"]})

    def test_flatten_integration(self):
        rng = np.random.default_rng(992)
        t = np.arange(700) * 0.05
        y = (
            1
            + 0.0003 * t
            + 0.02 * np.sin(2 * np.pi * t / 2.7)
            + rng.normal(0, 0.001, len(t))
        )
        cases = [
            (t, y, np.full(len(t), 0.001), window, "synthetic")
            for window in (3, 51, 101, 301, 1001)
        ]
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                table = hdul[1].data
                mask = (
                    np.isfinite(table["TIME"])
                    & np.isfinite(table["PDCSAP_FLUX"])
                    & np.isfinite(table["PDCSAP_FLUX_ERR"])
                    & (table["PDCSAP_FLUX_ERR"] > 0)
                )
                rows = np.flatnonzero(mask)
                rows = rows[np.argsort(table["TIME"][rows], kind="stable")]
                cases.append(
                    (
                        np.asarray(table["TIME"][rows], float),
                        np.asarray(table["PDCSAP_FLUX"][rows], float),
                        np.asarray(table["PDCSAP_FLUX_ERR"][rows], float),
                        101,
                        product["id"],
                    )
                )
        for t, y, errors, window, label in cases:
            data = dataset(t, y, errors)
            options = {
                "minimumPeriod": 0.51,
                "maximumPeriod": 8.0,
                "frequencyFactor": 2.0,
                "flatten": True,
                "windowLength": window,
            }
            flat = invoke(data, {"windowLength": window}, "lightcurve.flatten")[
                "validationOutput"
            ]["fields"]
            native_flat = lk.LightCurve(
                time=t, flux=y, flux_err=errors, time_format="bkjd"
            ).flatten(window_length=window)
            np.testing.assert_allclose(
                flat["flux"], native_flat.flux.value, rtol=1e-11, atol=1e-12
            )
            np.testing.assert_allclose(
                flat["fluxError"], native_flat.flux_err.value, rtol=1e-11, atol=1e-12
            )
            actual = invoke(data, options)["validationOutput"]["fields"]
            prepared = invoke(
                dataset(t, flat["flux"], flat["fluxError"]),
                options | {"flatten": False},
            )["validationOutput"]["fields"]
            self.assertEqual(actual, prepared)
            periods = grid(t, options)
            core = oracle(t, flat["flux"], periods).power.value[::-1]
            native = oracle(t, native_flat.flux.value, periods).power.value[::-1]
            np.testing.assert_allclose(actual["power"], core, rtol=RTOL, atol=ATOL)
            # Norm of a least-squares projection: amplitude change <= sqrt(2)*
            # sample perturbation.  The additional factor 1/sqrt(lambda_min)
            # bounds the finite fast-kernel Gram inverse rather than assuming
            # an exactly orthogonal projector. This is input-derived, not fitted.
            delta = float(
                np.max(abs(np.asarray(flat["flux"]) - native_flat.flux.value))
            )
            minimum_eigenvalue = float(np.min(gram_eigenvalues(t, periods)))
            bound = 2 * delta / np.sqrt(minimum_eigenvalue)
            np.testing.assert_array_less(
                abs(np.asarray(actual["power"]) - native),
                bound + RTOL * abs(native) + ATOL,
            )
            EVIDENCE.append(
                {
                    "label": label + "-flatten-window-" + str(window),
                    "inputSha256": hashlib.sha256(
                        json.dumps(data, sort_keys=True, allow_nan=False).encode()
                    ).hexdigest(),
                    "options": options,
                    "inputRows": len(t),
                    "trialCount": len(periods),
                    "flattenFluxMaxAbsDifference": delta,
                    "gramMinimumEigenvalue": minimum_eigenvalue,
                    "powerAnalyticalAbsoluteBound": bound,
                    "corePowerMaxAbsDifference": float(
                        np.max(abs(np.asarray(actual["power"]) - core))
                    ),
                    "pipelinePowerMaxAbsDifference": float(
                        np.max(abs(np.asarray(actual["power"]) - native))
                    ),
                    "peakIndexRust": int(np.argmax(actual["power"])),
                    "peakIndexNative": int(np.argmax(native)),
                    "parityCertified": True,
                    "classification": "identity-filter-roundoff"
                    if window == 3
                    else "flatten-integration",
                }
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--report", type=Path)
    args, rest = parser.parse_known_args()
    if args.binary:
        BINARY = args.binary
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True)
    started = datetime.now(UTC).isoformat()
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report and result.wasSuccessful():
        receipt = {
            "schemaVersion": 1,
            "startedAt": started,
            "completedAt": datetime.now(UTC).isoformat(),
            "environment": {
                "executionBackend": "apple-accelerate"
                if LightkurveLombScargleParityTests.native_backend
                else "portable",
                "platform": platform.platform(),
                "python": platform.python_version(),
                "lightkurve": lk.__version__,
                "astropy": astropy.__version__,
                "numpy": np.__version__,
            },
            "parityComplete": all(
                c.get("parityCertified") is not False for c in EVIDENCE
            ),
            "certifiedCaseCount": sum(
                c.get("parityCertified") is not False for c in EVIDENCE
            ),
            "scope": "Standalone Rust periodogram.lomb-scargle plus shared production explicit-frequency helper; no browser or WASM claims",
            "acceptance": {
                "period": "exact",
                "historicalPower": {"rtol": RTOL, "atol": ATOL},
                "newDomainPower": "Input-derived Bessel-tail, gamma_k reduction and Gram-eigenvalue perturbation envelope; bounded by independent 0.1% RMS variability cap; every strict exceedance explicitly saved",
                "flatten": "Prepared arrays strict 1e-11/1e-12, independent identical-array LS core strict historical tolerance; integrated amplitude perturbation <=2*maxabs(flux delta)/sqrt(min Gram eigenvalue)",
            },
            "exclusions": [
                "Alternate LS methods, normalizations, weights, nterms, masks and explicit public grids rejected; helper supports positive regular frequency grids only",
                "No universal discrete peak parity on identity-window roundoff or tied/flat spectra",
                "Certificate refuses excessively singular inputs or a bound above the scientific cap; not a proof over every accepted floating-point input",
            ],
            "sources": [
                {
                    "id": p["id"],
                    "url": p["url"],
                    "sha256": digest(acquire(CACHE, p, download=False)[0]),
                }
                for p in PRODUCTS
            ],
            "selection": "All finite TIME and selected flux rows, stable ascending TIME, no quality mask or subsampling; SAP and PDC separately, explicitly float64",
            "seed": 20261202,
            "rustBinarySha256": digest(BINARY),
            "cargoLockSha256": digest(ROOT / "Cargo.lock"),
            "testSourceSha256": digest(Path(__file__)),
            "wrapperSourceSha256": digest(
                Path(__file__).with_name("frequency_grid_wrapper.rs")
            ),
            "nativeBackendSourceSha256": digest(
                ROOT / "crates/astro-numerics/src/native_accelerate.rs"
            ),
            "rustBinary": str(BINARY),
            "uncertifiedCounterexampleCount": sum(
                c.get("parityCertified") is False for c in EVIDENCE
            ),
            "strictExceedanceCaseCount": sum(
                c.get("strictLegacyPolicyPassed") is False for c in EVIDENCE
            ),
            "rustSourceSha256": digest(
                BENCHMARK_DIR / "rust-provider/src/ops/lomb_scargle.rs"
            ),
            "rustc": subprocess.run(
                ["rustc", "--version"], capture_output=True, text=True, check=True
            ).stdout.strip(),
            "cases": EVIDENCE,
            "rejections": REJECTIONS,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
