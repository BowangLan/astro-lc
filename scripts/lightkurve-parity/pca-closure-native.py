"""Causal final-flux controls for every cached native-success PLD configuration.

Diagnostic substitutions never modify production extraction or the oracle. The
native PCA result's own storage/layout is retained when replacing its values.
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import lightkurve as lk
import numpy as np
from astropy import units as u
from lightkurve.correctors.designmatrix import DesignMatrix
from lightkurve.correctors.regressioncorrector import RegressionCorrector
from scipy.sparse import csr_matrix

from reference import ROOT, resolve_mask, write_json


def numeric_hash(values):
    array = np.asarray(values, dtype="<f8").ravel().copy()
    array[array == 0] = 0
    return hashlib.sha256(array.tobytes()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_application_hashes(expected):
    for path, digest in expected.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"Application source changed since TS capture: {path}")


def validate_portable_dependencies(expected):
    for dependency in expected.values():
        for key in ["package", "entrypoint"]:
            if file_hash(ROOT / dependency[key + "Path"]) != dependency[key + "Sha256"]:
                raise ValueError(f"Portable numerical dependency changed: {dependency[key + 'Path']}")


def compare(actual, expected):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape:
        return {"exact": False, "actualLength": len(a), "expectedLength": len(b)}
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    finite = np.isfinite(a) & np.isfinite(b)
    return {"exact": bool(same.all()), "mismatches": int((~same).sum()),
            "maxAbsoluteError": float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else None}


def run_native(source, config, stages, coefficients=None, models=None, dot_inputs=False, fit_inputs=False):
    tpf = lk.read(source["path"], quality_bitmask=0)
    aperture = resolve_mask(tpf, config["apertureMask"], config.get("customPixels"))
    options = {target: config[key] for key, target in {
        "pldOrder": "pld_order", "pcaComponents": "pca_components",
        "splineNKnots": "spline_n_knots", "splineDegree": "spline_degree",
        "normalizeBackgroundPixels": "normalize_background_pixels", "restoreTrend": "restore_trend",
        "sparse": "sparse", "sigma": "sigma", "niters": "niters"}.items()}
    options["propagate_errors"] = False  # Flux-independent; avoid repeated Monte Carlo work.
    if config["pldApertureMask"] != "auto":
        options["pld_aperture_mask"] = resolve_mask(tpf, config["pldApertureMask"], config.get("pldCustomPixels"), pld=True)
    options["background_aperture_mask"] = resolve_mask(tpf, config["backgroundApertureMask"], config.get("backgroundCustomPixels"), pld=True)
    if config["cadenceMask"] == "unflagged":
        options["cadence_mask"] = tpf.quality == 0
    original_pca = DesignMatrix.pca
    original_fit = RegressionCorrector._fit_coefficients
    original_correct = RegressionCorrector.correct
    pca_index, fit_index = 0, 0
    systems = []

    def substitute_pca(self, nterms=6, n_iter=10):
        nonlocal pca_index
        native = original_pca(self, nterms, n_iter)
        matrix = np.asarray(stages[pca_index]["vectors"], dtype=float).T
        if matrix.shape != native.values.shape:
            raise ValueError("PCA stage dimensions diverged")
        # Keep DataFrame and NumPy strides: layout can change native BLAS kernels.
        native.values[...] = matrix
        pca_index += 1
        return native

    def substitute_fit(self, *args, **kwargs):
        nonlocal fit_index
        if fit_inputs:
            mask = kwargs.get("cadence_mask", args[0] if args else None)
            if mask is None:
                mask = np.ones(len(self.lc.flux), dtype=bool)
            errors = self.lc.flux_err.value[mask]
            if np.all(~np.isfinite(self.lc.flux_err.value)):
                errors = np.ones(mask.sum())
            matrix = self.dmc.X[mask]
            variance = errors[:, None] ** 2
            if hasattr(matrix, "toarray"):
                precision = matrix.T.dot(matrix.multiply(csr_matrix(1 / variance))).toarray()
                target = matrix.T.dot(self.lc.flux[mask] / errors ** 2)
            else:
                precision = matrix.T.dot(matrix / variance)
                target = matrix.T.dot(self.lc.flux.value[mask] / errors ** 2)
            prior_sigma = kwargs.get("prior_sigma", args[2] if len(args) > 2 else None)
            prior_mu = kwargs.get("prior_mu", args[1] if len(args) > 1 else None)
            if prior_sigma is not None:
                precision = precision + np.diag(1. / prior_sigma ** 2)
                target = target + prior_mu / prior_sigma ** 2
            systems.append({"precision": precision, "target": np.asarray(target), "mask": mask})
        native_coefficients, error = original_fit(self, *args, **kwargs)
        if fit_inputs:
            systems[-1]["coefficients"] = native_coefficients
        result = native_coefficients if coefficients is None else np.asarray(coefficients[fit_index], dtype=float)
        fit_index += 1
        return result, error

    def substitute_models(self, *args, **kwargs):
        result = original_correct(self, *args, **kwargs)
        if models is not None:
            self.model_lc.flux = u.Quantity(np.asarray(models["model"], dtype=float), unit=self.lc.flux.unit)
            result.flux = self.lc.flux - self.model_lc.flux
            self.diagnostic_lightcurves["spline"].flux = u.Quantity(np.asarray(models["splineModel"], dtype=float), unit=self.lc.flux.unit)
        return result

    np.random.seed(config["randomSeed"] if config.get("randomSeed") is not None else 42)
    DesignMatrix.pca = substitute_pca
    RegressionCorrector._fit_coefficients = substitute_fit
    RegressionCorrector.correct = substitute_models
    try:
        corrector = tpf.to_corrector("pld", aperture_mask=aperture)
        result = corrector.correct(**options)
    finally:
        DesignMatrix.pca = original_pca
        RegressionCorrector._fit_coefficients = original_fit
        RegressionCorrector.correct = original_correct
    design = corrector.dmc.X.toarray() if hasattr(corrector.dmc.X, "toarray") else corrector.dmc.X
    output = {"flux": result.flux.value, "designHash": numeric_hash(design.T),
            "fitMask": corrector.cadence_mask & ~corrector.outlier_mask,
            "pcaCalls": pca_index, "fitCalls": fit_index}
    if fit_inputs:
        output["normalSystems"] = systems
    if dot_inputs:
        matrices = [("full", corrector.dmc.X, corrector.coefficients)]
        offset = 0
        for matrix in corrector.dmc.matrices:
            if matrix.name == "spline":
                matrices.append(("spline", matrix.X, corrector.coefficients[offset:offset + matrix.shape[1]]))
            offset += matrix.shape[1]
        output["dotInputs"] = []
        for name, matrix, weights in matrices:
            sparse = hasattr(matrix, "toarray")
            dense = matrix.toarray() if sparse else matrix
            expected = matrix.dot(weights)
            row = {"name": name, "columns": dense.T, "coefficients": weights, "expected": expected,
                   "layout": matrix.format if sparse else "C" if matrix.flags.c_contiguous else "F" if matrix.flags.f_contiguous else "strided",
                   "shape": matrix.shape, "strides": dense.strides,
                   "alignment64": int(dense.ctypes.data % 64)}
            if sparse:
                csr = matrix.tocsr()
                row.update(csrIndices=csr.indices, csrIndptr=csr.indptr)
            output["dotInputs"].append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case")
    args = parser.parse_args()
    plan = json.loads((args.cache / "workflows/plan.json").read_text())
    index = json.loads((args.cache / "workflows/reference-index.json").read_text())
    cases = {c["id"]: c for c in plan["cases"]}
    sources = {s["id"]: s for s in plan["sources"]}
    directory = args.cache / "pca-closure"
    paths = json.loads((directory / "actual-manifest.json").read_text())
    source_index = json.loads((directory / "source-index.json").read_text())
    application_hashes = source_index["applicationSourceHashes"]
    validate_application_hashes(application_hashes)
    validate_portable_dependencies(source_index["portableDependencies"])
    script_hash = file_hash(__file__)
    results = []
    for path in paths:
        actual = json.loads(Path(path).read_text())
        if args.case and args.case != actual["id"]:
            continue
        config = actual["config"]
        if actual["metadata"]["applicationSourceHashes"] != application_hashes:
            raise ValueError(f"Mixed TS source snapshots: {actual['id']}")
        if actual["metadata"]["portableDependencies"] != source_index["portableDependencies"]:
            raise ValueError(f"Mixed portable dependency snapshots: {actual['id']}")
        case = cases[actual["id"]]
        source = sources[case["dataset"]]
        fixture = json.loads((args.cache / "pld-prestage-audit" / (case["id"] + ".json")).read_text())
        reference_key = index["cases"][case["id"]]
        reference_path = args.cache / "references" / (reference_key + ".json")
        reference = json.loads(reference_path.read_text())
        js = next(run for run in actual["runs"] if run["mode"] == "actual")
        js_native_basis = next(run for run in actual["runs"] if run["mode"] == "native-pca")
        replay = run_native(source, config, fixture["stages"])
        native_js_basis = run_native(source, config, js["stages"])
        native_js_coefficients = run_native(source, config, js["stages"], js["coefficients"], fit_inputs=True)
        native_js_models = run_native(source, config, js["stages"], js["coefficients"], js)
        if len(js["stages"]) != len(fixture["stages"]):
            raise ValueError(f"PCA stage count differs: {case['id']}")
        if len(js["normalSystems"]) != len(native_js_coefficients["normalSystems"]) or len(js["coefficients"]) != len(js["normalSystems"]):
            raise ValueError(f"Regression iteration count differs: {case['id']}")
        pca_comparisons = [{"name": stage["name"], **compare(np.asarray(stage["vectors"]).ravel(), np.asarray(native["vectors"]).ravel())}
                           for stage, native in zip(js["stages"], fixture["stages"])]
        pca_exact = [stage["exact"] for stage in pca_comparisons]
        systems = []
        for iteration, (a, b) in enumerate(zip(js["normalSystems"], native_js_coefficients["normalSystems"])):
            systems.append({"iteration": iteration,
                            "precision": compare(np.asarray(a["precision"]).ravel(), b["precision"].ravel()),
                            "target": compare(a["target"], b["target"]),
                            "coefficients": compare(js["coefficients"][iteration], b["coefficients"]),
                            "maskExact": bool(np.array_equal(a["mask"], b["mask"]))})
        controls = {"nativeReplay": compare(replay["flux"], reference["flux"]),
                    "actualFinal": compare(js["flux"], reference["flux"]),
                    "jsWithNativePca": compare(js_native_basis["flux"], reference["flux"]),
                    "nativeWithJsPcaVsActualJs": compare(native_js_basis["flux"], js["flux"]),
                    "nativeWithJsPcaVsOriginalNative": compare(native_js_basis["flux"], reference["flux"]),
                    "nativeWithJsPcaAndCoefficientsVsActualJs": compare(native_js_coefficients["flux"], js["flux"]),
                    "nativeWithJsPcaCoefficientsAndModelsVsActualJs": compare(native_js_models["flux"], js["flux"])}
        design_exact = native_js_basis["designHash"] == js["designHash"]
        if not controls["nativeReplay"]["exact"] or not design_exact or not controls["nativeWithJsPcaCoefficientsAndModelsVsActualJs"]["exact"]:
            raise ValueError(f"Causal control failed: {case['id']} {controls} designExact={design_exact}")
        if not controls["nativeWithJsPcaAndCoefficientsVsActualJs"]["exact"] or not all(
                stage["precision"]["exact"] and stage["target"]["exact"] and stage["maskExact"] for stage in systems):
            raise ValueError(f"Unresolved post-PCA/pre-solve arithmetic: {case['id']}")
        first_pca = next((stage["name"] for stage in pca_comparisons if not stage["exact"]), None)
        row = {"id": case["id"], "dataset": case["dataset"], "config": config,
               "sourceSha256": source["sha256"], "rawInputSha256": file_hash(source["path"]),
               "referenceKey": reference_key, "referenceSha256": file_hash(reference_path),
               "actualSha256": file_hash(path), "actualArtifactSha256": file_hash(path),
               "nativeReplayExact": controls["nativeReplay"]["exact"],
               "nativeWithTsPcaCoefficientsModelsExact": controls["nativeWithJsPcaCoefficientsAndModelsVsActualJs"]["exact"],
               "firstDivergentStage": ("pca:" + first_pca if first_pca else
                                       "linear-solve" if any(not system["coefficients"]["exact"] for system in systems) else "none"),
               "pcaStageComparisons": pca_comparisons, "regressionSystems": systems,
               "pcaStagesExact": pca_exact, "sameTsBasisDesignExact": design_exact,
               "sameTsBasisFitMaskExact": bool(np.array_equal(native_js_basis["fitMask"], js["fitMask"])),
               "sameTsCoefficientsFitMaskExact": bool(np.array_equal(native_js_coefficients["fitMask"], js["fitMask"])),
               "controls": controls}
        results.append(row)
        write_json(directory / (case["id"] + ".control.json"), row)
        if len(results) % 25 == 0:
            print(f"Native PLD closure {len(results)}/{len(paths)}", flush=True)
    validate_application_hashes(application_hashes)
    validate_portable_dependencies(source_index["portableDependencies"])
    if file_hash(__file__) != script_hash:
        raise ValueError("Control generator changed during execution")
    report = {"schemaVersion": 2, "matrixSha256": plan["matrixSha256"], "cases": len(results),
              "applicationSourceHashes": application_hashes,
              "metadata": {"applicationSourceHashes": application_hashes,
                           "portableDependencies": source_index["portableDependencies"],
                           "controlGeneratorSha256": script_hash,
                           "actualRunnerSha256": source_index["runnerSha256"],
                           "referenceIndexSha256": file_hash(args.cache / "workflows/reference-index.json"),
                           "nativeEnvironment": index["environment"],
                           "controlVersion": 2, "actualCacheVersion": 2},
              "meaning": "All-case diagnostic substitutions. Exact final oracle and production calculations remain unchanged. Native storage layout is preserved. Final model substitution checks workflow arithmetic only.",
              "results": results}
    write_json(args.output or directory / "summary.json", report)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
