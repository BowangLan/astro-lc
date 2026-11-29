"""Localize default-case mismatches without changing extraction or relaxing equality."""

import argparse
import json
import subprocess
import warnings
from pathlib import Path

import lightkurve as lk
import numpy as np

from reference import ROOT, clean, write_json


def compare(actual, expected):
    a = np.array([np.nan if x == "NaN" else x for x in actual], dtype=float)
    b = np.asarray(expected, dtype=float)
    if a.shape != b.shape:
        return {"exact": False, "actualLength": len(a), "expectedLength": len(b)}
    equal = (a == b) | (np.isnan(a) & np.isnan(b))
    finite = np.isfinite(a) & np.isfinite(b)
    return {"exact": bool(equal.all()), "mismatches": int((~equal).sum()),
            "maxAbsoluteError": float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.cache / "smoke/plan.json").read_text())
    inputs, native = [], {}
    for source in plan["sources"]:
        if not source["capabilities"]["sff"]["available"]:
            continue
        obs = lk.read(source["path"], quality_bitmask=0)
        if source["kind"] == "tpf":
            lc = obs.to_lightcurve()
            np.random.seed(42)
            pld = obs.to_corrector("pld")
            pld.correct()
            raw = {"sap": {"flux": lc.flux.value, "fluxError": lc.flux_err.value,
                           "centroidCol": lc.centroid_col.value, "centroidRow": lc.centroid_row.value,
                           "aperturePixels": np.flatnonzero(obs._parse_aperture_mask("default"))},
                   "pld": {"aperturePixels": np.flatnonzero(pld.aperture_mask),
                           "pldPixels": np.flatnonzero(pld.pld_aperture_mask),
                           "backgroundPixels": np.flatnonzero(pld.background_aperture_mask)}}
            pixels = obs.flux.value[:, obs._parse_aperture_mask("default")]
            wide = np.zeros(len(pixels), dtype=np.float64)
            narrow = np.zeros(len(pixels), dtype=np.float32)
            for column in pixels.T:
                values = np.where(np.isnan(column), 0, column)
                wide += values
                narrow += values
            invalid = ~np.any(np.isfinite(pixels), axis=1) | np.all(obs.flux.value == 0, axis=(1, 2))
            wide[invalid] = narrow[invalid] = np.nan
            raw["wideSapFlux"] = wide
            raw["float32ReductionMatchesNative"] = compare(narrow, lc.flux.value)
        else:
            lc = obs
            raw = {}
        inputs.append({"id": source["id"], "path": source["path"], "mission": source["mission"],
                       "unit": str(lc.flux.unit), "time": lc.time.value, "flux": lc.flux.value,
                       "fluxError": lc.flux_err.value, "centroidCol": lc.centroid_col.value,
                       "centroidRow": lc.centroid_row.value})
        np.random.seed(42)
        raw["sff"] = lc.to_corrector("sff").correct().flux.value
        native[source["id"]] = raw
    path = args.cache / "diagnostic-inputs.json"
    write_json(path, inputs)
    subprocess.run(["bun", "scripts/lightkurve-parity/diagnose.ts", str(path)], cwd=ROOT, check=True)
    actual = json.loads(Path(str(path) + ".actual.json").read_text())
    results = []
    for source in actual:
        expected = native[source["id"]]
        result = {"id": source["id"]}
        if source.get("sap"):
            result["sap"] = {key: compare(source["sap"][key], values)
                             for key, values in expected["sap"].items()}
            result["pld"] = {key: compare(source["pld"][key], values)
                             for key, values in expected["pld"].items()}
            result["pld"]["appOrder"] = source["pld"]["order"]
            result["pld"]["appComponents"] = source["pld"]["components"]
            result["appSapMatchesFloat64Reduction"] = compare(source["sap"]["flux"], expected["wideSapFlux"])
            result["float32ReductionMatchesNative"] = expected["float32ReductionMatchesNative"]
        result["sffWithIdenticalNativeInputs"] = source["isolatedSff"] if "error" in source["isolatedSff"] else compare(source["isolatedSff"]["flux"], expected["sff"])
        results.append(result)
    write_json(args.output or args.cache / "diagnostics.json", clean(results))
    print(json.dumps(clean(results), indent=2))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
