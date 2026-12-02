"""Independent native Rust CBV comparisons against fresh installed Lightkurve."""

from __future__ import annotations
import argparse
from contextlib import redirect_stdout, nullcontext
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"
import astropy
import astropy.units as u
from astropy.table import Table
from astropy.time import Time
import lightkurve as lk
from lightkurve.correctors import CBVCorrector, DesignMatrix
from lightkurve.correctors.cbvcorrector import (
    KeplerCotrendingBasisVectors,
    TessCotrendingBasisVectors,
)
import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent
sys.path.insert(0, str(BENCHMARK))
from prepare_data import ROOT, digest, vector

BINARY = Path(
    os.environ.get("ASTRO_PARITY_BINARY", ROOT / "target/release/astro-benchmark-rust")
)
EVIDENCE = []
REJECTIONS = []
SENSITIVITY = []
EXECUTED_METHODS = set()
TRACE_MANIFEST = HERE / "trace-provider/Cargo.toml"
TRACE_TARGET = ROOT / ".cache/cbv-trace-target"
TRACE_BINARY = TRACE_TARGET / "release/astro-cbv-parity-trace"


def numeric(value):
    return np.asarray(
        [np.nan if v is None else v for v in value["values"]], dtype=float
    )


def reference(data, options, objective_trace=None):
    opts = dict(options)
    seed = opts.pop("random_seed", 42)
    solver = opts.pop("solver", "correct")
    neighbor = opts.pop("neighbor_flux", None)
    interpolation = opts.pop("interpolate_cbvs", False)
    extrapolation = opts.pop("extrapolate_cbvs", False)
    lc = lk.LightCurve(
        time=numeric(data["time"]),
        flux=numeric(data["flux"]) * u.electron / u.s,
        flux_err=(numeric(data["fluxError"]) * u.electron / u.s)
        if data.get("fluxError")
        else None,
        time_format="bkjd",
        meta={"MISSION": data.get("mission", "Kepler")},
    )
    lc["cadenceno"] = numeric(data["cadenceno"]).astype(int)
    corrector = CBVCorrector(
        lc,
        do_not_load_cbvs=True,
        interpolate_cbvs=interpolation,
        extrapolate_cbvs=extrapolation,
    )
    cbvs = []
    for item in data.get("cbvs", []):
        columns = {
            f"VECTOR_{key}": numeric(values) for key, values in item["vectors"].items()
        }
        columns["CADENCENO"] = numeric(item["cadenceno"]).astype(int)
        meta = {"CBV_TYPE": item["cbvType"], "MISSION": data.get("mission", "Kepler")}
        if item.get("band") is not None:
            meta["BAND"] = item["band"]
        cls = (
            TessCotrendingBasisVectors
            if data.get("mission") == "TESS"
            else KeplerCotrendingBasisVectors
        )
        cbv = cls(
            data=Table(columns, meta=meta),
            time=Time(numeric(item["time"]), format="bkjd", scale=lc.time.scale),
        )
        cbvs.append(
            cbv.interpolate(lc, extrapolate=extrapolation)
            if interpolation
            else cbv.align(lc)
        )
    corrector.cbvs = cbvs
    if "ext_dm" in opts and opts["ext_dm"] is not None:
        opts["ext_dm"] = DesignMatrix(
            np.asarray(opts["ext_dm"], dtype=float), name="external"
        )
    if "cadence_mask" in opts:
        opts["cadence_mask"] = np.asarray(opts["cadence_mask"], dtype=bool)
    opts.setdefault("cbv_type", ["SingleScale"])
    opts.setdefault("cbv_indices", [list(range(1, 9))])
    np.random.seed(seed)
    method = {
        "gaussian_prior": corrector.correct_gaussian_prior,
        "elasticnet": corrector.correct_elasticnet,
        "correct": corrector.correct,
    }[solver]
    original_objective = CBVCorrector._goodness_metric_obj_fun

    def observe_objective(self, alpha):
        value = original_objective(self, alpha)
        objective_trace.append({"alpha": float(alpha), "objective": float(value)})
        return value

    observer = (
        patch.object(CBVCorrector, "_goodness_metric_obj_fun", observe_objective)
        if objective_trace is not None
        else nullcontext()
    )
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()), observer:
        warnings.simplefilter("ignore")
        if neighbor is not None:
            neighbors = np.asarray(neighbor, dtype=float)
            mask = opts.get("cadence_mask", np.ones(len(lc), dtype=bool))
            neighbors = neighbors[:, mask]
            # Only acquisition/alignment is substituted: the scientific metric
            # and the complete Lightkurve optimizer remain upstream code.
            with patch(
                "lightkurve.correctors.metrics._download_and_preprocess_neighbors",
                return_value=([], neighbors),
            ):
                output = method(**opts)
        else:
            output = method(**opts)
    return output, corrector


def invoke(data, options):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "dataset.json"
        path.write_text(json.dumps(data, allow_nan=False))
        req = {
            "schemaVersion": 1,
            "case": {
                "id": "cbv-independent",
                "operation": "correctors.cbv",
                "datasetId": data["id"],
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
            input=json.dumps(req),
            text=True,
            capture_output=True,
            timeout=120,
            cwd=ROOT,
            check=False,
        )
    return json.loads(result.stdout)


def invoke_trace(data, options):
    result = subprocess.run(
        [str(TRACE_BINARY)],
        input=json.dumps({"dataset": data, "options": options}),
        text=True,
        capture_output=True,
        timeout=120,
        cwd=ROOT,
        check=True,
    )
    return json.loads(result.stdout)


def synthetic(n=128, mission="Kepler", seed=1):
    rng = np.random.default_rng(seed)
    time = np.cumsum(rng.uniform(0.018, 0.022, n)) + 1300
    phase = (time - time[0]) / (time[-1] - time[0])
    vectors = [
        np.sin(phase * 2 * np.pi),
        np.cos(phase * 3 * np.pi),
        (phase - 0.5) ** 2,
        rng.normal(0, 0.1, n),
    ]
    flux = 1000 + 2 * vectors[0] - 1.3 * vectors[1] + rng.normal(0, 0.1, n)
    errors = rng.uniform(0.08, 0.12, n)
    data = {
        "id": "synthetic",
        "kind": "lightcurve",
        "mission": mission,
        "unit": "e-/s",
        "time": vector(time),
        "flux": vector(flux),
        "fluxError": vector(errors),
        "sourceIndices": {"dtype": "uint32", "values": list(range(n))},
        "cadenceno": {"dtype": "int32", "values": list(range(1000, 1000 + n))},
    }
    data["cbvs"] = [
        {
            "cbvType": "SingleScale",
            "time": vector(time),
            "cadenceno": data["cadenceno"],
            "vectors": {str(i + 1): vector(values) for i, values in enumerate(vectors)},
        }
    ]
    return data


class CbvParityTests(unittest.TestCase):
    def setUp(self):
        EXECUTED_METHODS.add(self._testMethodName)

    def compare(self, data, options, label):
        options = {"random_seed": 42, **options}
        actual = invoke(data, options)
        self.assertEqual(actual["status"], "ok", actual)
        self.assertNotIn("validationError", actual)
        expected, corrector = reference(data, options)
        fields = actual["validationOutput"]["fields"]
        self.assertEqual(set(fields), {"flux", "fluxError"})
        metrics = {}
        for name, wanted in {
            "flux": expected.flux.value,
            "fluxError": expected.flux_err.value,
        }.items():
            left = np.asarray(fields[name], dtype=float)
            np.testing.assert_allclose(
                left,
                wanted,
                rtol=1e-11,
                atol=1e-10,
                equal_nan=True,
                err_msg=f"{label}:{name}",
            )
            if label == "real:gaussian_prior:0.0001:8":
                np.testing.assert_array_equal(
                    left, wanted, err_msg="historical zero-tolerance policy"
                )
            finite = np.isfinite(left) & np.isfinite(wanted)
            metrics[name] = {
                "status": "exact"
                if np.array_equal(left, wanted, equal_nan=True)
                else "within-tolerance",
                "length": len(left),
                "maxAbsDifference": float(
                    np.max(np.abs(left[finite] - wanted[finite]), initial=0)
                ),
            }
        envelope = None
        if options["solver"] == "gaussian_prior":
            x = corrector.dmc.X
            error = corrector.lc.flux_err.value
            if np.all(np.isfinite(error)):
                matrix = x.T @ (x / error[:, None] ** 2) + np.diag(
                    1 / corrector.dmc.prior_sigma**2
                )
                condition = float(np.linalg.cond(matrix))
                gamma = 8 * np.finfo(float).eps * (x.shape[0] + x.shape[1])
                # Input-derived forward-error envelope for floating normal
                # equations; diagnostic only, never relaxes the fixed cap above.
                envelope = {
                    "condition": condition,
                    "absoluteFluxBound": float(
                        gamma
                        * condition
                        * (1 + np.linalg.norm(x, np.inf))
                        * np.max(np.abs(numeric(data["flux"])))
                    ),
                }
        scientific = {
            key: value
            for key, value in data.items()
            if key not in {"sourceFitsPath", "provenance"}
        }
        EVIDENCE.append(
            {
                "label": label,
                "inputRows": len(data["time"]["values"]),
                "options": options,
                "inputSha256": hashlib.sha256(
                    json.dumps(scientific, sort_keys=True, allow_nan=False).encode()
                ).hexdigest(),
                "normalEquationRoundoffEnvelope": envelope,
                "provider": actual["provider"],
                "fields": metrics,
                "referenceAlpha": float(corrector.alpha),
            }
        )

    def test_real_kepler_vectors_and_solver_parameters(self):
        data = json.loads(
            (ROOT / ".cache/astro-benchmark/datasets/kepler-cbv-469.json").read_text()
        )
        for solver in ("gaussian_prior", "elasticnet"):
            for alpha in (0.0, 1e-4, 0.1, 10.0):
                for indices in ([1, 2], list(range(1, 9))):
                    with self.subTest(solver=solver, alpha=alpha, indices=indices):
                        self.compare(
                            data,
                            {
                                "solver": solver,
                                "alpha": alpha,
                                "cbv_type": ["SingleScale"],
                                "cbv_indices": [indices],
                            },
                            f"real:{solver}:{alpha}:{len(indices)}",
                        )

    def test_synthetic_masks_clipping_and_external_design(self):
        for mission in ("Kepler", "K2", "TESS"):
            for seed in (1, 3, 7):
                data = synthetic(mission=mission, seed=seed)
                n = len(data["time"]["values"])
                for solver in ("gaussian_prior", "elasticnet"):
                    opts = {
                        "solver": solver,
                        "alpha": 0.01,
                        "cbv_indices": [[1, 2, 3]],
                        "cadence_mask": [i % 7 != 0 for i in range(n)],
                    }
                    if solver == "gaussian_prior":
                        opts.update(sigma=3.0, niters=3)
                    with self.subTest(mission=mission, seed=seed, solver=solver):
                        self.compare(data, opts, f"synthetic:{mission}:{seed}:{solver}")
                opts = {
                    "solver": "gaussian_prior",
                    "alpha": 0.03,
                    "cbv_type": None,
                    "cbv_indices": None,
                    "ext_dm": [[v - 0.5, (v - 0.5) ** 2] for v in np.linspace(0, 1, n)],
                }
                self.compare(data, opts, f"external:{mission}:{seed}")

    def test_elasticnet_l1_ridge_and_iteration_contracts(self):
        for ratio in (0.0, 0.5, 1.0):
            for iterations in (1, 3, 1000):
                data = synthetic(seed=3)
                self.compare(
                    data,
                    {
                        "solver": "elasticnet",
                        "alpha": 0.01,
                        "l1_ratio": ratio,
                        "max_iter": iterations,
                        "tol": 1e-6,
                        "cbv_indices": [[1, 2, 3]],
                    },
                    f"elasticnet:ratio={ratio}:iters={iterations}",
                )

    def test_elasticnet_zero_iteration_convergence(self):
        for ratio in (0.0, 0.5, 1.0):
            self.compare(
                synthetic(seed=3),
                {
                    "solver": "elasticnet",
                    "alpha": 0.01,
                    "l1_ratio": ratio,
                    "max_iter": 1000,
                    "tol": 1.0,
                    "cbv_indices": [[1, 2, 3]],
                },
                f"elasticnet:initial-convergence:{ratio}",
            )

    def test_active_clipping_mask_and_vector_all(self):
        for iterations in (1, 2, 8):
            for sigma in (2.0, 4.0):
                data = synthetic(seed=7)
                data["flux"]["values"][30] += 10.0
                data["flux"]["values"][31] -= 7.0
                self.compare(
                    data,
                    {
                        "solver": "gaussian_prior",
                        "alpha": 0.01,
                        "sigma": sigma,
                        "niters": iterations,
                        "cbv_indices": ["ALL"],
                    },
                    f"clipping:{sigma}:{iterations}",
                )
        data = synthetic(seed=7)
        import copy

        data["cbvs"] = copy.deepcopy(data["cbvs"])
        for item in data["cbvs"]:
            order = np.arange(len(item["time"]["values"]))[::-1]
            for key in ("time", "cadenceno"):
                item[key]["values"] = np.asarray(item[key]["values"])[order].tolist()
            for values in item["vectors"].values():
                values["values"] = np.asarray(values["values"])[order].tolist()
        self.compare(
            data,
            {"solver": "gaussian_prior", "alpha": 0.01, "cbv_indices": [[2, 1]]},
            "reordered-calibration",
        )

    def test_absent_error_output_and_invalid_partial_errors(self):
        for missing in ("absent", "all-nan"):
            for solver in ("gaussian_prior", "elasticnet"):
                data = synthetic()
                if missing == "absent":
                    data.pop("fluxError")
                else:
                    data["fluxError"]["values"] = [None] * 128
                self.compare(
                    data,
                    {"solver": solver, "alpha": 0.0, "cbv_indices": [[1, 2]]},
                    f"missing-error:{missing}:{solver}",
                )

    def test_invalid_observed_uncertainties_reject_on_both_sides(self):
        for value in (0.0, -1.0, None):
            data = synthetic()
            data["fluxError"]["values"][5] = value
            options = {
                "solver": "gaussian_prior",
                "alpha": 0.1,
                "cbv_indices": [[1, 2]],
            }
            result = invoke(data, options)
            self.assertEqual(result["status"], "error", result)
            with self.assertRaises(ValueError):
                reference(data, options)
            REJECTIONS.append(
                {"label": f"invalid-observed-error:{value}", "status": "both-reject"}
            )

    def test_seeded_uncertainty_propagation(self):
        for seed in (0, 42, 91):
            data = synthetic(seed=seed + 1)
            self.compare(
                data,
                {
                    "solver": "gaussian_prior",
                    "alpha": 0.1,
                    "cbv_indices": [[1, 2, 3]],
                    "propagate_errors": True,
                    "random_seed": seed,
                },
                f"uncertainty:{seed}",
            )

    def test_interpolation_and_multiple_tess_bands(self):
        for extrapolate in (False, True):
            data = synthetic(mission="TESS")
            base = data["cbvs"][0]
            for key in ("time", "cadenceno"):
                base[key] = {**base[key], "values": base[key]["values"][2:-2:2]}
            for key, value in base["vectors"].items():
                value["values"] = value["values"][2:-2:2]
            self.compare(
                data,
                {
                    "solver": "gaussian_prior",
                    "alpha": 0.1,
                    "cbv_indices": [[1, 2]],
                    "interpolate_cbvs": True,
                    "extrapolate_cbvs": extrapolate,
                },
                f"interpolate:{extrapolate}",
            )
        data = synthetic(mission="TESS")
        import copy

        for kind, band in (("MultiScale", 1), ("Spike", None)):
            other = copy.deepcopy(data["cbvs"][0])
            other["cbvType"] = kind
            if band is not None:
                other["band"] = band
            data["cbvs"].append(other)
        self.compare(
            data,
            {
                "solver": "gaussian_prior",
                "alpha": 1.0,
                "cbv_type": ["SingleScale", "MultiScale.1", "Spike"],
                "cbv_indices": [[1], [2], [3]],
            },
            "multiple-tess-types",
        )

    def test_optimizer_with_resident_neighbor_metric(self):
        for seed, n in ((1, 128), (2, 77), (8, 128), (19, 256)):
            data = synthetic(n=n, seed=seed)
            rng = np.random.default_rng(78)
            phase = np.linspace(0, 1, n)
            neighbors = [
                (np.sin(phase * 2 * np.pi) + rng.normal(0, 0.1, n)).tolist(),
                rng.normal(0, 1, n).tolist(),
            ]
            for over, under in ((0.0, 0.5), (0.5, 0.0), (0.5, 0.5)):
                opts = {
                    "solver": "correct",
                    "cbv_indices": [[1, 2]],
                    "alpha_bounds": [0.001, 10.0],
                    "max_iter": 15,
                    "target_over_score": over,
                    "target_under_score": under,
                    "neighbor_flux": neighbors,
                }
                if seed == 8:
                    opts["cadence_mask"] = [i % 9 != 0 for i in range(n)]
                if seed == 19 and over > 0 and under == 0:
                    # Executed separately as an unaccepted sensitivity control,
                    # not omitted or counted as an array-parity pass.
                    continue
                with self.subTest(seed=seed, over=over, under=under):
                    self.compare(
                        data, opts, f"optimizer:seed={seed}:over={over}:under={under}"
                    )

    def test_optimizer_roundoff_selection_regression(self):
        data = synthetic(n=256, seed=19)
        options = {
            "solver": "correct",
            "random_seed": 42,
            "cbv_indices": [[1, 2]],
            "alpha_bounds": [0.001, 10.0],
            "max_iter": 15,
            "target_over_score": 0.5,
            "target_under_score": 0.0,
        }
        native_trace = []
        expected, corrector = reference(data, options, native_trace)
        actual = invoke(data, options)
        observed = invoke_trace(data, options)
        self.assertEqual(actual["status"], "ok", actual)
        self.assertEqual(observed["status"], "ok", observed)
        left = np.asarray(actual["validationOutput"]["fields"]["flux"], dtype=float)
        np.testing.assert_array_equal(
            left, np.asarray(observed["fields"]["flux"], dtype=float)
        )
        rust_alpha = observed["trace"]["selected_alpha"]
        native_alpha = float(corrector.alpha)
        fixed_options = {
            "solver": "gaussian_prior",
            "alpha": rust_alpha,
            "random_seed": 42,
            "cbv_indices": [[1, 2]],
        }
        fixed, fit = reference(data, fixed_options)
        np.testing.assert_array_equal(left, fixed.flux.value)
        self.assertFalse(
            np.any(fit.outlier_mask),
            "resolvent derivation assumes identical selected fit rows",
        )
        x = fit.dmc.X
        errors = fit.lc.flux_err.value
        scale = np.median(errors) ** 2
        normal = x.T @ (x / errors[:, None] ** 2)
        b = x.T @ (fit.lc.flux.value / errors**2)
        a = normal + np.eye(x.shape[1]) * rust_alpha / scale
        bmatrix = normal + np.eye(x.shape[1]) * native_alpha / scale
        resolvent = x @ np.linalg.solve(a, np.linalg.solve(bmatrix, b))
        centered_bound = abs(rust_alpha - native_alpha) / scale * np.ptp(resolvent)
        difference = np.abs(left - expected.flux.value)
        self.assertLessEqual(float(difference.max()), float(centered_bound) + 1e-10)
        # This independent cap is not selected from the observed difference.
        scientific_cap = 0.001 * numeric(data["fluxError"])
        within_scientific_cap = bool(np.all(difference <= scientific_cap))
        strict_match = bool(
            np.all(difference <= 1e-10 + 1e-11 * np.abs(expected.flux.value))
        )
        rust_trace = observed["trace"]["evaluations"]
        common = []
        for native, rust in zip(native_trace, rust_trace):
            if native["alpha"] != rust["alpha"]:
                break
            common.append(abs(native["objective"] - rust["objective"]))
        self.assertGreaterEqual(len(common), 3)
        self.assertLessEqual(max(common), 8 * np.finfo(float).eps)
        common_seed_scores = []
        for alpha in (native_alpha, rust_alpha):
            _, candidate = reference(data, {**fixed_options, "alpha": alpha})
            candidate.optimization_params = {
                "target_over_score": 0.5,
                "target_under_score": 0.0,
                "cadence_mask": None,
                "over_metric_nSamples": 1,
            }
            np.random.seed(42)
            common_seed_scores.append(float(candidate._goodness_metric_obj_fun(alpha)))
        SENSITIVITY.append(
            {
                "label": "optimizer-seed19-overfit-roundoff",
                "acceptedArrayParity": strict_match,
                "scientificCapFractionOfError": 0.001,
                "withinScientificCap": within_scientific_cap,
                "maxScientificCapRatio": float(np.max(difference / scientific_cap)),
                "maxFluxDifference": float(difference.max()),
                "centeredResolventBound": float(centered_bound),
                "rustAlpha": rust_alpha,
                "nativeAlpha": native_alpha,
                "fixedAlphaFit": "exact",
                "commonInitialEvaluations": len(common),
                "maxInitialObjectiveDifference": max(common),
                "objectiveAtChosenAlphasCommonSeed": common_seed_scores,
                "objectiveRoundoffEnvelope": 8 * np.finfo(float).eps,
                "objectiveSpreadCommonSeed": abs(
                    common_seed_scores[0] - common_seed_scores[1]
                ),
                "nativeTrace": native_trace,
                "rustTrace": rust_trace,
                "classification": "array-match"
                if strict_match
                else "unaccepted-optimizer-sensitivity-counterexample",
            }
        )

    def test_rejections_are_explicit(self):
        data = synthetic()
        for options in (
            {"solver": "correct"},
            {"solver": "gaussian_prior", "alpha": -1.0},
            {"solver": "elasticnet", "l1_ratio": 2.0},
            {"solver": "gaussian_prior", "unknown_parameter": 1},
            {"cbv_indices": [[0]], "solver": "gaussian_prior"},
        ):
            with self.subTest(options=options):
                result = invoke(data, options)
                self.assertEqual(result["status"], "error", result)
                REJECTIONS.append(
                    {"options": options, "status": "explicit-contract-rejection"}
                )

    def test_optimizer_metrics_disabled(self):
        for bounds in ([0.01, 0.01], [0.001, 0.1]):
            data = synthetic()
            self.compare(
                data,
                {
                    "solver": "correct",
                    "cbv_indices": [[1, 2, 3]],
                    "alpha_bounds": bounds,
                    "max_iter": 12,
                    "target_over_score": 0.0,
                    "target_under_score": 0.0,
                },
                f"optimizer:disabled:{bounds}",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--allow-known-counterexamples",
        action="store_true",
        help="Save diagnostic evidence without claiming full array parity",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--binary", type=Path, default=BINARY)
    args, rest = parser.parse_known_args()
    BINARY = args.binary.resolve()
    if args.download:
        from prepare_data import prepare

        prepare(ROOT / ".cache/astro-benchmark", download=True)
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            str(TRACE_MANIFEST),
            "--target-dir",
            str(TRACE_TARGET),
            "--features",
            "native-accelerate",
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    started = datetime.now(timezone.utc).isoformat()
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    full_coverage = EXECUTED_METHODS == set(
        unittest.defaultTestLoader.getTestCaseNames(CbvParityTests)
    )
    parity_complete = (
        full_coverage
        and bool(SENSITIVITY)
        and all(item["acceptedArrayParity"] for item in SENSITIVITY)
    )
    if args.report and result.wasSuccessful():
        real_path = ROOT / ".cache/astro-benchmark/datasets/kepler-cbv-469.json"
        provenance = json.loads(real_path.read_text())["provenance"]
        sources = []
        for source in provenance["sources"]:
            if digest(Path(source["path"])) != source["sha256"]:
                raise ValueError("Pinned raw CBV/observation source hash mismatch")
            sources.append({key: source[key] for key in ("id", "url", "sha256")})
        report = {
            "schemaVersion": 1,
            "parityComplete": parity_complete,
            "executedTests": sorted(EXECUTED_METHODS),
            "testSummary": {
                "methods": result.testsRun,
                "acceptedOrdinaryCases": len(EVIDENCE),
                "optimizerControls": len(SENSITIVITY),
                "explicitRejections": len(REJECTIONS),
            },
            "status": "scoped-array-parity"
            if parity_complete
            else (
                "known-optimizer-counterexample"
                if any(not item["acceptedArrayParity"] for item in SENSITIVITY)
                else "partial-coverage"
            ),
            "startedAt": started,
            "completedAt": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "lightkurve": lk.__version__,
                "astropy": astropy.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
            },
            "scope": "CBV corrected flux/errors; Gaussian-prior, elasticnet, resident-neighbor bounded optimization; finite sorted float64 time/flux, positive or explicitly absent errors; seeded propagation uses explicit native-accelerate backend",
            "sources": sources,
            "realSelection": provenance["selection"],
            "preparedDatasetSha256": digest(real_path),
            "tolerances": {
                "rtol": 1e-11,
                "atol": 1e-10,
                "historicalGaussian8": "exact",
            },
            "excluded": [
                "automatic neighbor acquisition/search inside timed kernel",
                "nonfinite/zero target median for neighbor metric",
                "upstream all-NaN invalid Gaussian fits with missing errors and nonzero alpha",
                "seeded uncertainty equality for portable Cholesky fallback",
                "full diagnostics/coefficient metadata outside serialized provider output",
            ],
            "residentNeighborInputs": "Synthetic preprocessed neighbors; only native acquisition helper substituted, upstream metric and optimizer unmodified",
            "rejections": REJECTIONS,
            "rustBinarySha256": digest(BINARY),
            "testSourceSha256": digest(Path(__file__)),
            "rustSourceSha256": digest(BENCHMARK / "rust-provider/src/ops/cbv.rs"),
            "sharedSourceSha256": {
                str(path.relative_to(ROOT)): digest(path)
                for path in (
                    BENCHMARK / "rust-provider/src/ops/lomb_scargle.rs",
                    ROOT / "crates/astro-numerics/src/native_accelerate.rs",
                    ROOT / "crates/astro-numerics/src/numpy_random.rs",
                )
            },
            "rustc": subprocess.run(
                ["rustc", "--version"], text=True, capture_output=True, check=True
            ).stdout.strip(),
            "optimizerSensitivityControls": SENSITIVITY,
            "traceBinarySha256": digest(TRACE_BINARY),
            "traceSourceSha256": digest(HERE / "trace-provider/src/main.rs"),
            "traceCargoLockSha256": digest(HERE / "trace-provider/Cargo.lock"),
            "cases": EVIDENCE,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    unaccepted = any(not item["acceptedArrayParity"] for item in SENSITIVITY)
    if result.wasSuccessful() and unaccepted:
        print(
            "CBV optimizer counterexample remains unaccepted; see optimizerSensitivityControls in the report.",
            file=sys.stderr,
        )
    sys.exit(
        0
        if result.wasSuccessful()
        and (not unaccepted or args.allow_known_counterexamples)
        else 1
    )
