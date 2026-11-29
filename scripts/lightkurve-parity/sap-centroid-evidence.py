"""Reproduce independent SAP-mask/quadratic-coordinate evidence for SFF triage.

Uses existing selected FITS inputs and the workflow plan; never searches or
downloads. Native coordinates and masks are checkpointed by source/config and
Python/source environment. The TypeScript reporter separately measures the
production library and joins cases to the requested current algorithm report.
"""

import argparse
import hashlib
import inspect
import json
import subprocess
import warnings
from pathlib import Path

import lightkurve as lk
import numpy as np

from reference import ROOT, environment, resolve_mask, write_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar_fit(patch, inverse, center_col, center_row):
    """Historical uncontracted sequential baseline used only to choose a
    diagnostic cadence that exposed the original bug. The reporter separately
    checks the fixed kernel against the actual production helper and native.
    """
    coefficients = []
    for row in inverse[1:]:
        accumulator = 0.0
        for weight, value in zip(row, patch):
            accumulator += float(weight) * float(value)
        coefficients.append(accumulator)
    b, c, d, e, f = coefficients
    determinant = 4 * d * f - e * e
    if not np.isfinite(determinant) or abs(determinant) < 1e-6:
        return np.nan, np.nan
    return (center_col - (2 * f * b - c * e) / determinant,
            center_row - (2 * d * c - b * e) / determinant)


def fit_example(tpf, mask, native_col, native_row, inverse):
    """Find an actual coordinate discrepancy for the old sequential formulation,
    preserving the native source dtype while filling its 3x3 patch.
    """
    for cadence, image in enumerate(tpf.flux.value):
        image = image.copy()
        image[~mask] = np.nan
        center_row, center_col = np.unravel_index(np.nanargmax(image), image.shape)
        center_row = max(1, min(center_row, image.shape[0] - 2))
        center_col = max(1, min(center_col, image.shape[1] - 2))
        patch = image[center_row - 1:center_row + 2, center_col - 1:center_col + 2].copy()
        patch[np.isnan(patch)] = np.nanmean(patch)
        flat = patch.flatten()
        scalar_col, scalar_row = scalar_fit(flat, inverse, center_col, center_row)
        equal_col = scalar_col + tpf.column == native_col[cadence]
        equal_row = scalar_row + tpf.row == native_row[cadence]
        if (equal_col or np.isnan(scalar_col) and np.isnan(native_col[cadence])) and (
            equal_row or np.isnan(scalar_row) and np.isnan(native_row[cadence])
        ):
            continue
        _, b, c, d, e, f = inverse @ flat
        determinant = 4 * d * f - e**2
        return {"cadence": cadence, "centerCol": center_col, "centerRow": center_row,
                "patch": flat, "matrix": inverse[1:], "coefficients": (inverse @ flat)[1:],
                "determinant": determinant,
                "localCoordinates": [center_col - (2 * f * b - c * e) / determinant,
                                     center_row - (2 * d * c - b * e) / determinant]}
    return None


def export_native(plan, path, metadata):
    design = np.array([[1, x, y, x * x, x * y, y * y]
                       for y in [-1, 0, 1] for x in [-1, 0, 1]])
    inverse = np.linalg.inv(design.T @ design) @ design.T
    rows = []
    sampled_groups = set()
    for source in plan["sources"]:
        if source["kind"] != "tpf":
            continue
        tpf = lk.read(source["path"], quality_bitmask=0)
        for case in plan["cases"]:
            config = case["config"]
            if (case["dataset"] != source["id"] or config["method"] != "sap"
                    or config["centroidMethod"] != "quadratic"):
                continue
            row = {"id": case["id"], "error": None, "mask": None, "maskError": None}
            try:
                mask = resolve_mask(tpf, config["apertureMask"], config.get("customPixels"), config)
                row["mask"] = np.flatnonzero(mask)
            except Exception as error:
                row["maskError"] = row["error"] = f"{type(error).__name__}: {error}"
                rows.append(row)
                continue
            try:
                col, row_coord = tpf.estimate_centroids(mask, method="quadratic")
                row.update(col=col.value, row=row_coord.value)
                group = (source["id"], config["apertureMask"])
                if group not in sampled_groups:
                    example = fit_example(tpf, mask, col.value, row_coord.value, inverse)
                    if example is not None:
                        row["fitExample"] = example
                        sampled_groups.add(group)
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            rows.append(row)
    write_json(path, {"schemaVersion": 1, "metadata": metadata, "cases": rows})
    print(f"Exported {len(rows)} native quadratic references: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--suite", default="workflows")
    parser.add_argument("--algorithm-report", type=Path,
                        default=ROOT / "docs/lightkurve-algorithm-results.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/lightkurve-sap-centroid-evidence.json")
    parser.add_argument("--export-only", action="store_true",
                        help="Refresh independent native arrays without requiring an application report")
    args = parser.parse_args()
    plan = json.loads((args.cache / args.suite / "plan.json").read_text())
    sources = [{"id": s["id"], "sha256": s["sha256"]}
               for s in plan["sources"] if s["kind"] == "tpf"]
    for source in plan["sources"]:
        if source["kind"] == "tpf" and digest(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Input checksum mismatch: {source['id']}")
    native_env = environment()
    native_env["sourceHashes"]["utils.py"] = digest(Path(inspect.getfile(lk.utils)))
    metadata = {"matrixSha256": plan["matrixSha256"], "sourceFits": sources,
                "nativeEnvironment": native_env, "exporterSha256": digest(Path(__file__))}
    native_path = args.cache / "sap-centroid-evidence/native.json"
    native_path.parent.mkdir(parents=True, exist_ok=True)
    if not native_path.exists() or json.loads(native_path.read_text()).get("metadata") != metadata:
        export_native(plan, native_path, metadata)
    else:
        print(f"Reused native quadratic references: {native_path}", flush=True)
    if args.export_only:
        return
    subprocess.run(["bun", str(Path(__file__).with_suffix(".ts")),
                    "--cache", str(args.cache.resolve()), "--suite", args.suite,
                    "--native-reference", str(native_path.resolve()),
                    "--algorithm-report", str(args.algorithm_report.resolve()),
                    "--output", str(args.output.resolve())], cwd=ROOT, check=True)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
