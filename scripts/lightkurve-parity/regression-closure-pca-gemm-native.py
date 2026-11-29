"""Capture actual fbpca initial projection arithmetic on cached PLD defaults.

Native fbpca still runs unchanged, including its RNG stream and decompositions.
Only diagnostic wrappers record the first multiplication and pre-LU basis.
"""
import gzip
import hashlib
import json
from pathlib import Path

import fbpca
import lightkurve as lk
import numpy as np
from lightkurve.correctors.designmatrix import DesignMatrix
from lightkurve.correctors.regressioncorrector import RegressionCorrector
from reference import ROOT, clean, resolve_mask, write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def numeric_hash(values):
    array = np.asarray(values, dtype="<f8").ravel().copy()
    array[array == 0] = 0
    return {"length": len(array), "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def flags(matrix):
    return {"shape": matrix.shape, "dtype": str(matrix.dtype),
            "c": bool(matrix.flags.c_contiguous), "f": bool(matrix.flags.f_contiguous),
            "strides": matrix.strides}


cache = ROOT / ".cache/lightkurve-parity"
directory = cache / "regression-closure-pca-gemm"
directory.mkdir(exist_ok=True)
plan = json.loads((cache / "workflows/plan.json").read_text())
sources = {source["id"]: source for source in plan["sources"]}
original_pca = DesignMatrix.pca
original_mult = fbpca.mult
original_lu = fbpca.lu
original_correct = RegressionCorrector.correct
current = {}
stages = []


def capture_mult(left, right):
    result = original_mult(left, right)
    if "left" not in current:
        current.update(left=np.asarray(left).copy(), right=np.asarray(right).copy(),
                       product=np.asarray(result).copy(), leftFlags=flags(left), rightFlags=flags(right))
    return result


def capture_lu(matrix, *args, **kwargs):
    if "initialBasis" not in current:
        current["initialBasis"] = np.asarray(matrix).copy()
    return original_lu(matrix, *args, **kwargs)


def capture_pca(self, nterms=6, n_iter=10):
    current.clear()
    matrix = self.values
    center = matrix.sum(axis=0) / len(matrix)
    result = original_pca(self, nterms, n_iter)
    record = {"name": self.name, "count": min(nterms, matrix.shape[1]),
              "inputFlags": flags(matrix), "inputHash": numeric_hash(matrix.T),
              "centerHash": numeric_hash(center), "center": center,
              "input": np.asarray(matrix), "mode": "randomized" if "left" in current else "direct-svd",
              **current}
    stages.append(record)
    return result


def skip_fit(self, design_matrix_collection, **kwargs):
    self.design_matrix_collection = design_matrix_collection
    trend = self.lc.copy()
    trend.flux = self.lc.flux * 0
    self.diagnostic_lightcurves = {"spline": trend}
    return self.lc.copy()


DesignMatrix.pca = capture_pca
RegressionCorrector.correct = skip_fit
fbpca.mult = capture_mult
fbpca.lu = capture_lu
manifest = []
try:
    for case in plan["cases"]:
        config = case["config"]
        if config["method"] != "pld" or case["label"] != "dialog-defaults" or not case["available"]:
            continue
        source = sources[case["dataset"]]
        tpf = lk.read(source["path"], quality_bitmask=0)
        aperture = resolve_mask(tpf, config["apertureMask"], config.get("customPixels"))
        corrector = tpf.to_corrector("pld", aperture_mask=aperture)
        options = {target: config[key] for key, target in {
            "pldOrder": "pld_order", "pcaComponents": "pca_components", "splineNKnots": "spline_n_knots",
            "splineDegree": "spline_degree", "normalizeBackgroundPixels": "normalize_background_pixels",
            "restoreTrend": "restore_trend", "sparse": "sparse", "sigma": "sigma", "niters": "niters"}.items()}
        options["propagate_errors"] = False
        if config["pldApertureMask"] != "auto":
            options["pld_aperture_mask"] = resolve_mask(tpf, config["pldApertureMask"], config.get("pldCustomPixels"), pld=True)
        options["background_aperture_mask"] = resolve_mask(tpf, config["backgroundApertureMask"], config.get("backgroundCustomPixels"), pld=True)
        np.random.seed(config.get("randomSeed") if config.get("randomSeed") is not None else 42)
        stages.clear()
        corrector.correct(**options)
        audit = json.loads((cache / "pld-prestage-audit" / (case["id"] + ".json")).read_text())
        if len(stages) != len(audit["stages"]):
            raise ValueError("Native PCA call count drift")
        for stage, prior in zip(stages, audit["stages"]):
            if stage["inputHash"] != prior["input"] or stage["centerHash"] != prior["center"]:
                raise ValueError("Native PCA input/centering drift")
        payload = {"schemaVersion": 1, "id": case["id"], "sourceId": source["id"],
                   "sourceSha256": digest(source["path"]), "matrixSha256": plan["matrixSha256"],
                   "generatorSha256": digest(__file__), "stages": stages}
        path = directory / (source["id"] + ".json.gz")
        with gzip.open(path, "wt") as stream:
            json.dump(clean(payload), stream, allow_nan=False, separators=(",", ":"))
        manifest.append({"id": case["id"], "path": str(path), "sha256": digest(path)})
        print(source["id"], [(stage["name"], stage["inputFlags"]["shape"], stage["mode"]) for stage in stages], flush=True)
finally:
    DesignMatrix.pca = original_pca
    RegressionCorrector.correct = original_correct
    fbpca.mult = original_mult
    fbpca.lu = original_lu
write_json(directory / "manifest.json", manifest)
