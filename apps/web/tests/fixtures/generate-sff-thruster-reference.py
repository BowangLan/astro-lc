"""Offline native Gaussian/thruster/window regressions from the cached SFF audit.

These three centroid families previously diverged for 36 finite-grid cases.
Run the main SFF pre-stage audit first; no network requests are performed here.
"""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import warnings

import numpy as np
from astropy.modeling import fitting, models
from lightkurve.correctors.sffcorrector import _estimate_arclength, _get_thruster_firings, _get_window_points
import scipy.optimize


def main():
    root = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=root / ".cache/lightkurve-parity/sff-prestage-audit/manifest.json")
    args = parser.parse_args()
    manifest = {case["id"]: case for case in json.loads(args.manifest.read_text())}
    cases = []
    for case_id in ["kepler-tpf-sff-315d346fa7f3ec1c", "tess-cutout-sff-4b885588bc01d47b",
                    "tess-cutout-sff-7f3949be1066c53e"]:
        source = manifest[case_id]
        data = json.loads(Path(source["inputPath"]).read_text())
        numeric = lambda values: np.asarray([np.nan if value == "NaN" else value for value in values], dtype=float)
        col, row = numeric(data["centroidCol"]), numeric(data["centroidRow"])
        keep = np.isfinite(col) & np.isfinite(row) & np.isfinite(numeric(data["flux"])) & np.isfinite(numeric(data["fluxError"]))
        col, row = col[keep], row[keep]
        arc = _estimate_arclength(col, row)
        acceleration = np.gradient(np.gradient(arc))
        density, edges = np.histogram(acceleration[np.isfinite(acceleration)],
                                      np.arange(-.5, .5, .0001), density=True)
        bins = edges[1:] - np.median(np.diff(edges))
        fitter = fitting.LevMarLSQFitter()
        gaussian = fitter(models.Gaussian1D(amplitude=100, mean=0, stddev=.01),
                          bins, density, weights=density ** .5)
        cases.append({"id": case_id, "config": source["config"],
                      "arclength": arc.tolist(), "centroidCol": col.tolist(), "centroidRow": row.tolist(),
                      "histogram": {"length": len(bins), "start": float(bins[0]),
                                    "step": float(bins[1] - bins[0]),
                                    "nonzeroDensity": [[int(i), float(density[i])] for i in np.flatnonzero(density)]},
                      "gaussian": gaussian.parameters.tolist(), "functionEvaluations": int(fitter.fit_info["nfev"]),
                      "terminationCode": int(fitter.fit_info["ierr"]),
                      "thrusterIndices": np.flatnonzero(_get_thruster_firings(arc)).tolist(),
                      "windowPoints": _get_window_points(col, row, source["options"]["windows"],
                                                           breakindex=source["options"]["breakindex"]).tolist()})
    fixture = {"packages": {name: importlib.metadata.version(name) for name in ["lightkurve", "astropy", "numpy", "scipy"]},
               "scipyMinpackWrapperSha256": hashlib.sha256(Path(inspect.getfile(scipy.optimize.leastsq)).read_bytes()).hexdigest(),
               "cases": cases}
    Path(__file__).with_name("sff-thruster-reference.json").write_text(json.dumps(fixture, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
