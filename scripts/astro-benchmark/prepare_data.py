"""Prepare cached, real MAST observations for algorithm performance benchmarks.

No correctness grid or reference-output arrays are generated. Existing pinned
parity-download files are reused read-only; missing downloads require --download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

from benchmark import validate_artifact_path

ROOT = Path(__file__).resolve().parents[2]
PRODUCTS = ROOT / "scripts/lightkurve-parity/products.json"
SELECTION_VERSION = 1
CALIBRATIONS = {
    "kepler-prf": {
        "filename": "kplr15.2_2011265_prf.fits",
        "url": "https://archive.stsci.edu/missions/kepler/fpc/prf/kplr15.2_2011265_prf.fits",
    },
    "kepler-cbv": {
        "filename": "kplr2009131105131-q00-d25_lcbv.fits",
        "url": "https://archive.stsci.edu/missions/kepler/cbv/kplr2009131105131-q00-d25_lcbv.fits",
    },
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def vector(value, dtype=None):
    array = np.asarray(value, dtype=dtype)
    dtype_name = array.dtype.name
    if dtype_name not in {"float32", "float64", "int32", "uint32"}:
        array = array.astype(np.float64)
        dtype_name = "float64"
    return {
        "dtype": dtype_name,
        "values": [float(x) if np.isfinite(x) else None for x in array.reshape(-1)],
    }


def acquire(cache: Path, source: dict, download: bool, reuse_parity=False):
    cached = cache / "raw" / source["filename"]
    reused = ROOT / ".cache/lightkurve-parity/raw" / source["filename"]
    path = cached if cached.exists() else reused if reuse_parity and reused.exists() else cached
    receipt = path.with_name(path.name + ".json")
    origin = "benchmark-cache" if path == cached else "parity-cache"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}; run prepare with --download once.")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {source['url']}", file=sys.stderr, flush=True)
        response = requests.get(source["url"], timeout=(15, 180))
        response.raise_for_status()
        temporary = path.with_name(path.name + ".partial")
        temporary.write_bytes(response.content)
        with fits.open(temporary, memmap=False) as hdul:
            hdul.verify("exception")
        actual = digest(temporary)
        if source.get("sha256") and actual != source["sha256"]:
            temporary.unlink()
            raise ValueError(f"Downloaded source hash mismatch: {source['filename']}")
        temporary.replace(path)
        write_json(receipt, {"url": source["url"], "sha256": actual, "origin": "download"})
        origin = "download"
    actual = digest(path)
    if source.get("sha256") and actual != source["sha256"]:
        raise ValueError(f"Pinned source hash mismatch: {path}")
    if receipt.exists():
        saved_receipt = json.loads(receipt.read_text())
        if saved_receipt.get("sha256") != actual:
            raise ValueError(f"Source receipt hash mismatch: {receipt}")
        origin = saved_receipt.get("origin", origin)
    elif not source.get("sha256"):
        raise ValueError(f"Unpinned cache file needs its original receipt: {receipt}")
    with fits.open(path, memmap=False) as hdul:
        hdul.verify("exception")
    return path.resolve(), {"id": source.get("id", source["filename"]), "url": source["url"],
                            "path": str(path.resolve()), "sha256": actual, "origin": origin}


def sample_rows(raw: Path, count: int, kind: str):
    with fits.open(raw, memmap=False) as hdul:
        data = hdul[1].data
        valid = np.isfinite(data["TIME"])
        if kind == "pixels":
            pixels = data["FLUX"]
            valid &= np.any(np.isfinite(pixels) & (pixels != 0), axis=(1, 2))
        else:
            valid &= np.isfinite(data["SAP_FLUX"]) & (data["SAP_FLUX"] > 0)
            valid &= np.isfinite(data["SAP_FLUX_ERR"]) & (data["SAP_FLUX_ERR"] > 0)
            for column in ["MOM_CENTR1", "MOM_CENTR2"]:
                if column in data.names:
                    valid &= np.isfinite(data[column])
        rows = np.flatnonzero(valid)
        rows = rows[np.argsort(data["TIME"][rows], kind="stable")]
        if len(rows) > count:
            rows = rows[np.linspace(0, len(rows) - 1, count, dtype=int)]
        return rows


def selected_fits(raw: Path, output: Path, rows):
    with fits.open(raw, memmap=False) as hdul:
        copied = fits.HDUList([hdu.copy() for hdu in hdul])
        copied[1] = fits.BinTableHDU(data=hdul[1].data[rows], header=hdul[1].header.copy())
        output.parent.mkdir(parents=True, exist_ok=True)
        copied.writeto(output, overwrite=True, checksum=True)
        copied.close()


def data_base(identifier, kind, raw, source, count, cache):
    import lightkurve as lk
    rows = sample_rows(raw, count, "pixels" if kind in {"pixels", "prf"} else "lightcurve")
    path = cache / "inputs" / f"{identifier}.fits"
    receipt = path.with_suffix(".receipt.json")
    key = {"sourceSha256": source["sha256"], "selectionVersion": SELECTION_VERSION,
           "requestedCadences": count, "rows": rows.tolist()}
    if path.exists():
        if not receipt.exists():
            raise ValueError(f"Prepared FITS is missing its receipt: {receipt}")
        old = json.loads(receipt.read_text())
        if old.get("selection") != key or old.get("sha256") != digest(path):
            raise ValueError(f"Prepared FITS receipt is stale or corrupted: {path}")
    else:
        selected_fits(raw, path, rows)
        write_json(receipt, {"selection": key, "sha256": digest(path)})
    native = lk.read(path, quality_bitmask="none", **({"flux_column": "sap_flux"} if kind not in {"pixels", "prf"} else {}))
    time = np.asarray(native.time.value, dtype=np.float64)
    mission = native.mission
    result = {"schemaVersion": 1, "id": identifier, "kind": kind, "mission": mission,
              "time": vector(time), "sourceIndices": vector(np.arange(len(time)), np.uint32),
              "unit": "e-/s", "sourceFitsPath": str(path.resolve()),
              "timeMetadata": {"unit": "d", "format": native.time.format,
                               "scale": native.time.scale,
                               "referenceBjd": 2457000 if mission == "TESS" else 2454833},
              "provenance": {"sources": [source], "selection": key,
                             "preparedFitsSha256": digest(path), "qualityPolicy": "all quality flags retained"}}
    if kind in {"pixels", "prf"}:
        shape = native.flux.shape
        mask = np.asarray(native.pipeline_mask, dtype=bool)
        result["pixelFrames"] = {"width": shape[2], "height": shape[1],
            "values": vector(native.flux.value), "errors": vector(native.flux_err.value),
            "background": vector(native.flux_bkg.value),
            "cadenceRows": vector(np.arange(len(time)), np.uint32),
            "pipelineMask": mask.reshape(-1).tolist(), "column": int(native.column), "row": int(native.row)}
        result["channel"] = int(native.channel)
        result["targetId"] = int(native.targetid)
        result["posCorr1"] = vector(native.pos_corr1)
        result["posCorr2"] = vector(native.pos_corr2)
        with warnings_quiet():
            sap = native.to_lightcurve(aperture_mask="pipeline")
        result["flux"] = vector(sap.flux.value)
        result["fluxError"] = vector(sap.flux_err.value)
        result["centroidCol"] = vector(sap.centroid_col.value)
        result["centroidRow"] = vector(sap.centroid_row.value)
    else:
        result["flux"] = vector(native.flux.value)
        result["fluxError"] = vector(native.flux_err.value)
        result["centroidCol"] = vector(native.centroid_col.value)
        result["centroidRow"] = vector(native.centroid_row.value)
    result["cadenceno"] = vector(native.cadenceno, np.int32)
    return result, native


def warnings_quiet():
    import warnings
    return warnings.catch_warnings(action="ignore")


def prf_calibration(path, channel, module, output):
    hdus = []
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul[1:6]:
            height, width = hdu.data.shape
            hdus.append({"width": width, "height": height, "data": vector(hdu.data),
                         **{key.lower(): float(hdu.header[key]) for key in ["CRVAL1P", "CRVAL2P", "CDELT1P", "CDELT2P"]}})
    return {"channel": channel, "module": module, "output": output, "hdus": hdus}


def attach_cbvs(dataset, native, path, source):
    from lightkurve.correctors.cbvcorrector import KeplerCotrendingBasisVectors
    with fits.open(path, memmap=False) as hdul:
        cbv = KeplerCotrendingBasisVectors.from_hdu(hdul, module=15, output=2)
    cbv.time.format = native.time.format
    aligned = cbv.align(native)
    vectors = {str(index): vector(np.asarray(aligned[f"VECTOR_{index}"]), np.float64) for index in range(1, 9)}
    dataset["cbvs"] = [{"cbvType": "SingleScale", "time": vector(aligned.time.value),
                        "cadenceno": vector(aligned.cadenceno, np.int32), "vectors": vectors}]
    dataset["provenance"]["sources"].append(source)


def prf_priors(native):
    centroid_col, centroid_row = native.estimate_centroids(aperture_mask="pipeline")
    flux = native.flux.value
    background = native.flux_bkg.value
    return {
        "star_priors": [{"col": {"kind": "gaussian", "mean": float(np.nanmedian(centroid_col.value)),
                                  "variance": float(np.nanstd(centroid_col.value) ** 2)},
                         "row": {"kind": "gaussian", "mean": float(np.nanmedian(centroid_row.value)),
                                  "variance": float(np.nanstd(centroid_row.value) ** 2)},
                         "flux": {"kind": "uniform", "lower": float(0.5 * np.nanmax(flux[0])),
                                   "upper": float(2 * np.nansum(flux[0]) + 1e-10)},
                         "targetId": int(native.targetid)}],
        "background_prior": {"flux": {"kind": "gaussian", "mean": float(np.nanmedian(background)),
                                       "variance": float(max(np.nanstd(background) ** 2, 1e-12))}},
        "fit_background": True, "fit_focus": False, "fit_motion": False,
        "loss_function": "poisson", "optimizer_method": "powell", "max_iter": 50, "tol": 1e-4,
    }


def period_options(dataset, method, trials):
    time = np.asarray(dataset["time"]["values"])
    span = float(time[-1] - time[0])
    minimum, maximum = 0.5, 10.0
    # Place the desired last grid point strictly inside the range so both IEEE-754
    # implementations produce the same bounded workload even at floor boundaries.
    step = (1 / minimum - 1 / maximum) / (trials - 0.5)
    factor = step * span ** 2 / 0.1 if method == "bls" else step * 5 * span
    return {"minimumPeriod": minimum, "maximumPeriod": maximum, "frequencyFactor": factor,
            "durations": [0.1, 0.2], "flatten": False, "windowLength": 101}


def producer_identity():
    import astropy
    import lightkurve
    return {"sourceSha256": digest(Path(__file__)), "selectionVersion": SELECTION_VERSION,
            "dependencies": {"numpy": np.__version__, "astropy": astropy.__version__,
                             "lightkurve": lightkurve.__version__}}


def cache_dataset(path: Path, dataset: dict, producer: dict):
    receipt = path.with_suffix(".receipt.json")
    identity = {"producer": producer, "sources": [source["sha256"] for source in dataset["provenance"]["sources"]],
                "selection": dataset["provenance"]["selection"]}
    serialized = (json.dumps(dataset, separators=(",", ":"), allow_nan=False) + "\n").encode()
    expected_sha = hashlib.sha256(serialized).hexdigest()
    if path.exists():
        if not receipt.exists():
            raise ValueError(f"Prepared dataset is missing its receipt: {receipt}")
        saved = json.loads(receipt.read_text())
        if saved.get("sha256") != digest(path):
            raise ValueError(f"Prepared dataset is corrupted: {path}")
        if saved.get("identity") == identity:
            if saved["sha256"] != expected_sha:
                raise ValueError(f"Same producer/input identity generated different dataset bytes: {path}")
            return
    write_json(path, dataset)
    write_json(receipt, {"identity": identity, "sha256": expected_sha})


def prepare(cache: Path, download=False):
    cache = cache.resolve()
    validate_artifact_path(cache / "manifest.json")
    cache.mkdir(parents=True, exist_ok=True)
    producer = producer_identity()
    products = {entry["id"]: entry for entry in json.loads(PRODUCTS.read_text())["products"]}
    sources = {}
    for identifier in ["kepler-tpf", "k2-tpf", "kepler-lc", "tess-lc"]:
        sources[identifier] = acquire(cache, products[identifier], download, reuse_parity=True)
    prf_path, prf_source = acquire(cache, {"id": "kepler-prf", **CALIBRATIONS["kepler-prf"]}, download)
    cbv_path, cbv_source = acquire(cache, {"id": "kepler-cbv", **CALIBRATIONS["kepler-cbv"]}, download)
    definitions = [("kepler-pixels-473", "pixels", "kepler-tpf", 473),
                   ("k2-pixels-512", "pixels", "k2-tpf", 512),
                   ("tess-curve-4096", "lightcurve", "tess-lc", 4096),
                   ("kepler-cbv-469", "cbv", "kepler-lc", 469),
                   ("kepler-prf-8", "prf", "kepler-tpf", 8)]
    datasets = []
    natives = {}
    values = {}
    for identifier, kind, source_id, count in definitions:
        raw, source = sources[source_id]
        data, native = data_base(identifier, kind, raw, source, count, cache)
        if kind == "cbv":
            attach_cbvs(data, native, cbv_path, cbv_source)
        if kind == "prf":
            data["calibration"] = prf_calibration(prf_path, 50, 15, 2)
            data["provenance"]["sources"].append(prf_source)
        data["provenance"]["preparation"] = producer
        target = cache / "datasets" / f"{identifier}.json"
        cache_dataset(target, data, producer)
        datasets.append({"id": identifier, "path": str(target.relative_to(cache)), "kind": kind,
                         "cadences": len(data["time"]["values"]), "mission": data["mission"],
                         "sha256": digest(target), "provenance": data["provenance"]})
        natives[identifier] = native
        values[identifier] = data
    cases = [
        {"id": "sap-kepler-sum", "operation": "photometry.sap", "datasetId": "kepler-pixels-473",
         "options": {"aperture_mask": "pipeline", "flux_method": "sum", "centroid_method": "moments"}},
        {"id": "sap-k2-mean", "operation": "photometry.sap", "datasetId": "k2-pixels-512",
         "options": {"aperture_mask": "pipeline", "flux_method": "mean", "centroid_method": "moments"}},
        {"id": "pld-kepler-default", "operation": "correctors.pld", "datasetId": "kepler-pixels-473",
         "options": {"random_seed": 42}},
        {"id": "pld-k2-order1-pca4", "operation": "correctors.pld", "datasetId": "k2-pixels-512",
         "options": {"pld_order": 1, "pca_components": 4, "random_seed": 42}},
        {"id": "sff-k2-windows20", "operation": "correctors.sff", "datasetId": "k2-pixels-512",
         "options": {"windows": 20, "bins": 5, "timescale": 1.5, "restore_trend": False, "random_seed": 42},
         "notes": ["Fixed pipeline SAP input and centroids prepared once outside timing."]},
        {"id": "cbv-kepler-gaussian8", "operation": "correctors.cbv", "datasetId": "kepler-cbv-469",
         "options": {"solver": "gaussian_prior", "cbv_type": ["SingleScale"], "cbv_indices": [list(range(1, 9))], "alpha": 1e-4}},
        {"id": "prf-kepler-powell8", "operation": "photometry.prf", "datasetId": "kepler-prf-8",
         "options": prf_priors(natives["kepler-prf-8"]),
         "notes": ["Eight real cadences, one star, background fitted; 50 Powell iterations maximum.",
                   "Both initialize each frame from priors by default. TypeScript also estimates flux uncertainties and supports opt-in warm starts; native TPFModel.fit returns no uncertainties.",
                   "Native calls Lightkurve TPFModel.fit sequentially; PRFPhotometry.run(parallel=False) uses removed itertools.imap in Lightkurve 2.6.0."]},
        {"id": "flatten-tess-window101", "operation": "lightcurve.flatten", "datasetId": "tess-curve-4096",
         "options": {"windowLength": 101, "polyorder": 2, "breakTolerance": 5, "iterations": 3, "sigma": 3}},
        {"id": "flatten-tess-window301", "operation": "lightcurve.flatten", "datasetId": "tess-curve-4096",
         "options": {"windowLength": 301, "polyorder": 2, "breakTolerance": 5, "iterations": 3, "sigma": 3}},
        {"id": "fold-tess-period3", "operation": "lightcurve.fold", "datasetId": "tess-curve-4096",
         "options": {"period": 3.0, "epoch": float(values["tess-curve-4096"]["time"]["values"][0])}},
        {"id": "outliers-tess-sigma5", "operation": "lightcurve.outliers", "datasetId": "tess-curve-4096",
         "options": {}, "notes": ["Production TypeScript mask uses iterative 5-sigma clipping, up to five iterations."]},
        {"id": "bls-tess-grid1024", "operation": "periodogram.bls", "datasetId": "tess-curve-4096",
         "options": period_options(values["tess-curve-4096"], "bls", 1024),
         "notes": ["1024 common trial periods, 0.5–10 days, durations 0.1 and 0.2 days; no flattening.",
                   "TypeScript ports the Astropy fast BLS likelihood search and reference ARM64 contracted multiply-add operations."]},
        {"id": "lomb-scargle-tess-grid1024", "operation": "periodogram.lomb-scargle", "datasetId": "tess-curve-4096",
         "options": period_options(values["tess-curve-4096"], "lomb-scargle", 1024),
         "notes": ["1024 common trial periods, 0.5–10 days; no flattening.",
                   "Both providers report equal-weight amplitude power using fast low-rank NUFFT LS; floating-point implementations may differ."]},
    ]
    manifest = {"schemaVersion": 1, "selectionVersion": SELECTION_VERSION, "preparation": producer,
                "description": "Representative real-data algorithm timing workloads; not correctness tests.",
                "datasets": datasets, "cases": cases}
    path = cache / "manifest.json"
    write_json(path, manifest)
    print(f"Prepared {len(datasets)} datasets and {len(cases)} cases: {path}", file=sys.stderr)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/astro-benchmark")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    try:
        prepare(args.cache, args.download)
    except Exception as error:
        parser.exit(1, f"Benchmark preparation failed: {error}\n")


if __name__ == "__main__":
    main()
