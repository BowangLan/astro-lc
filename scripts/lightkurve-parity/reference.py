"""Generate independent, checkpointed Lightkurve oracle outputs; never downloads.

Source/config/environment hashes key each reference. Existing entries are reused
on restart. Output arrays are native Lightkurve arrays: no padding, rounding, or
renormalization to make them agree with the application.
"""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import platform
import signal
import sys
import traceback
import warnings
from pathlib import Path

import lightkurve as lk
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else "NaN" if np.isnan(value) else "+Infinity" if value > 0 else "-Infinity"
    if isinstance(value, np.generic):
        return value.item()
    return value


def sha(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(clean(value), separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def resolve_mask(tpf, preset, pixels=None, config=None, pld=False):
    if preset == "custom":
        mask = np.zeros(tpf.shape[1:], dtype=bool)
        mask.flat[pixels or []] = True
        return mask
    if preset == "threshold" and config is not None:
        reference = {"center": "center", "all": None,
                     "custom": (config["referencePixelCol"], config["referencePixelRow"])}[config["referencePixelMode"]]
        return tpf.create_threshold_mask(threshold=config["threshold"], reference_pixel=reference)
    if pld and preset == "default":
        preset = "threshold"
    return tpf._parse_aperture_mask(preset)


def calculate(source, config):
    np.random.seed(config.get("randomSeed") if config.get("randomSeed") is not None else 42)
    method = config["method"]
    mask = None
    if source["kind"] == "tpf":
        tpf = lk.read(source["path"], quality_bitmask=0)
        mask = resolve_mask(tpf, config["apertureMask"], config.get("customPixels"),
                            config if method == "sap" else None)
    if method == "sap":
        lc = tpf.to_lightcurve(method="sap", aperture_mask=mask,
                              flux_method=config["fluxMethod"], centroid_method=config["centroidMethod"])
    else:
        options = {"restore_trend": config["restoreTrend"], "sparse": config["sparse"],
                   "sigma": config["sigma"], "niters": config["niters"],
                   "propagate_errors": config["propagateErrors"]}
        if method == "pld":
            corrector = tpf.to_corrector("pld", aperture_mask=mask)
            options.update(pld_order=config["pldOrder"], pca_components=config["pcaComponents"],
                           spline_n_knots=config["splineNKnots"], spline_degree=config["splineDegree"],
                           normalize_background_pixels=config["normalizeBackgroundPixels"])
            if config["pldApertureMask"] != "auto":
                options["pld_aperture_mask"] = resolve_mask(tpf, config["pldApertureMask"], config.get("pldCustomPixels"), pld=True)
            options["background_aperture_mask"] = resolve_mask(tpf, config["backgroundApertureMask"], config.get("backgroundCustomPixels"), pld=True)
            quality = tpf.quality
        else:
            if config["inputSource"] == "tpf":
                lc = tpf.to_lightcurve(method="sap", aperture_mask=mask,
                                      flux_method=config["fluxMethod"], centroid_method=config["centroidMethod"])
            else:
                lc = lk.read(source["path"], quality_bitmask=0, flux_column=config["seriesName"].lower())
            corrector = lc.to_corrector("sff")
            quality = lc.quality
            options.update(windows=config["windows"], bins=config["bins"], timescale=config["timescale"],
                           breakindex=config["breakindex"], degree=config["degree"])
        if config["cadenceMask"] == "unflagged":
            options["cadence_mask"] = np.asarray(quality) == 0
        lc = corrector.correct(**options)
    return {"error": None, "time": lc.time.value, "flux": lc.flux.value,
            "fluxError": lc.flux_err.value,
            "aperturePixels": None if mask is None else np.flatnonzero(mask),
            "fluxDtype": str(lc.flux.value.dtype)}


def environment():
    package = Path(inspect.getfile(lk)).parent
    files = ["targetpixelfile.py", "lightcurve.py", "correctors/pldcorrector.py",
             "correctors/sffcorrector.py", "correctors/regressioncorrector.py",
             "correctors/designmatrix.py", "io/kepler.py", "io/tess.py", "io/qlp.py"]
    return {"python": sys.version, "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ["lightkurve", "numpy", "scipy", "astropy", "patsy", "fbpca"]},
            "sourceHashes": {name: sha((package / name).read_bytes()) for name in files},
            "oracleSha256": sha(Path(__file__).read_bytes()), "defaultSeed": 42}


def timeout(_signum, _frame):
    raise TimeoutError("Lightkurve oracle exceeded per-case time limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--suite", choices=["smoke", "workflows"], default="workflows")
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()
    plan = json.loads((args.cache / args.suite / "plan.json").read_text())
    env = environment()
    sources = {s["id"]: s for s in plan["sources"]}
    for source in sources.values():
        if sha(Path(source["path"]).read_bytes()) != source["sha256"]:
            raise ValueError(f"Input checksum mismatch: {source['id']}")
    directory = args.cache / "references"
    directory.mkdir(parents=True, exist_ok=True)
    index = {}
    signal.signal(signal.SIGALRM, timeout)
    for i, case in enumerate(plan["cases"]):
        if not case["available"]:
            continue
        source = sources[case["dataset"]]
        key = sha(json.dumps({"input": source["sha256"], "config": case["config"],
                              "environment": env}, sort_keys=True).encode())
        path = directory / f"{key}.json"
        index[case["id"]] = key
        if not path.exists():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                signal.alarm(args.timeout)
                try:
                    result = calculate(source, case["config"])
                except Exception as error:
                    result = {"error": f"{type(error).__name__}: {error}",
                              "traceback": traceback.format_exc()}
                finally:
                    signal.alarm(0)
                result["warnings"] = list(dict.fromkeys(str(w.message) for w in caught))
            write_json(path, result)
        if (i + 1) % 25 == 0:
            print(f"Reference {i + 1}/{len(plan['cases'])}: {case['id']}", flush=True)
    write_json(args.cache / args.suite / "reference-index.json",
               {"matrixSha256": plan["matrixSha256"], "environment": env, "cases": index})
    print(f"Saved/reused {len(index)} oracle outputs", flush=True)


if __name__ == "__main__":
    main()
