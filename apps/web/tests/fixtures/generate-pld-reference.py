"""Regenerate golden data with the pinned upstream Lightkurve implementation.

Run from the repository root with apps/api/.venv/bin/python. Python is used only
to generate test fixtures; studio extraction runs entirely in TypeScript.
"""

import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits
import lightkurve.correctors.pldcorrector as pld_module
from lightkurve.targetpixelfile import KeplerTargetPixelFile, TargetPixelFileFactory


REVISION = "f762d52b09f0e928b691e4a5700dcb849fcbcb27"
EXPECTED_SOURCE_HASHES = {
    "pldcorrector.py": "66f5e71a18096a2518f168a9e96f770962cc6930a0293f6188cfc46b3e4548fa",
    "regressioncorrector.py": "ce4553a41ce4db87dfb0c23b63ad3f34c043e17f6653a665a5986507ef883812",
    "designmatrix.py": "94bde95b61b373ebae978f218741b2783d9132f06fc1a410b3c8cfd9102275a5",
}


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def dataset(mission):
    count, height, width = 400, 5, 5
    time = np.arange(count) * 0.02 + 100
    rows, columns = np.mgrid[:height, :width]
    rng = np.random.default_rng(7123)
    factory = TargetPixelFileFactory(count, height, width)
    for i, t in enumerate(time):
        dx = 0.18 * np.sin(i * 0.17)
        dy = 0.12 * np.cos(i * 0.13)
        image = np.exp(-((columns - 2 - dx) ** 2 + (rows - 2 - dy) ** 2) / 0.65)
        image /= image.sum()
        stellar = 10000 * (1 + 0.002 * np.sin(i * 0.012))
        if 180 <= i < 190:
            stellar *= 0.99
        gain = 1 + 0.02 * columns - 0.01 * rows
        background = 25 + 4 * np.sin(i * 0.071)
        flux = stellar * image * gain + background + rng.normal(0, 0.4, image.shape)
        error = np.sqrt(np.abs(flux)) / 10
        factory.add_cadence(i, flux=flux, flux_err=error,
                            header={"TSTART": t - 0.005, "TSTOP": t + 0.005})
    # The factory stores pixel arrays as FITS float32, as real products do.
    tpf = KeplerTargetPixelFile(
        factory._hdulist(hdu0_keywords={"MISSION": mission},
                         ext_info={"1CRV5P": 0, "2CRV5P": 0}),
        quality_bitmask=0,
    )
    assert tpf.meta["MISSION"] == mission
    return tpf


def run_case(tpf, name, options, pixels=None):
    np.random.seed(42)
    aperture = None
    if pixels is not None:
        aperture = np.zeros(tpf.shape[1:], bool)
        aperture.flat[pixels] = True
    corrector = pld_module.PLDCorrector(tpf, aperture_mask=aperture)
    python_options = dict(options)
    if "cadence_mask" in python_options:
        python_options["cadence_mask"] = np.array(python_options["cadence_mask"], bool)
    try:
        result = corrector.correct(**python_options)
    except (AssertionError, ValueError) as error:
        return {
            "name": name, "storage": "float64" if tpf.flux.value.dtype.itemsize == 8 else "float32",
            "options": options, "pixels": pixels, "error": type(error).__name__,
            "comparison": "error", "aperturePixels": [], "pldPixels": [],
            "backgroundPixels": [], "flux": [], "fluxError": [], "model": [],
            "modelError": [], "outlierMask": [], "components": {},
        }
    rank_sensitive = (tpf.meta["MISSION"] == "K2"
                      and options.get("pld_order", 3) > 1
                      and options.get("pca_components", 16) >= corrector.pld_aperture_mask.sum()
                      and np.array_equal(corrector.aperture_mask, corrector.pld_aperture_mask))
    return clean({
        "name": name,
        "error": None,
        "comparison": "rank-sensitive" if rank_sensitive else "pointwise",
        "storage": "float64" if tpf.flux.value.dtype.itemsize == 8 else "float32",
        "options": options,
        "pixels": pixels,
        "aperturePixels": np.flatnonzero(corrector.aperture_mask),
        "pldPixels": np.flatnonzero(corrector.pld_aperture_mask),
        "backgroundPixels": np.flatnonzero(corrector.background_aperture_mask),
        "flux": result.flux.value,
        "fluxError": result.flux_err.value,
        "model": corrector.model_lc.flux.value,
        "modelError": corrector.model_lc.flux_err.value,
        "outlierMask": corrector.outlier_mask,
        "components": {key: lc.flux.value for key, lc in corrector.diagnostic_lightcurves.items()},
    })


def main():
    source_dir = Path(inspect.getfile(pld_module)).parent
    for filename, expected in EXPECTED_SOURCE_HASHES.items():
        actual = hashlib.sha256((source_dir / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"{filename} differs from pinned upstream {REVISION}: {actual}")
    output = {
        "upstreamRevision": REVISION,
        "sourceHashes": EXPECTED_SOURCE_HASHES,
        "versions": {name: importlib.metadata.version(name)
                     for name in ["lightkurve", "numpy", "scipy", "astropy", "patsy", "fbpca"]},
        "seed": 42,
        "datasets": [],
    }
    for mission in ["K2", "TESS"]:
        tpf = dataset(mission)
        cases = [run_case(tpf, "defaults", {})]
        cases.append(run_case(tpf, "without-restored-trend", {"restore_trend": False}))
        cases.append(run_case(tpf, "explicit-aperture-and-masks", {
            "pld_order": 1, "pca_components": 3, "pld_aperture_mask": "all",
            "background_aperture_mask": "background", "spline_n_knots": 8,
        }, pixels=[6, 7, 8, 11, 12, 13, 16, 17, 18]))
        protected = [not 178 <= i < 192 for i in range(len(tpf.time))]
        cases.append(run_case(tpf, "protected-transit", {"cadence_mask": protected}))
        original = tpf.hdu[1]
        columns = [
            fits.Column(name=column.name, format="25D", dim="(5,5)", unit=column.unit,
                        array=original.data[column.name].astype(np.float64))
            if column.name in ["FLUX", "FLUX_ERR"] else column
            for column in original.columns
        ]
        tpf.hdu[1] = fits.BinTableHDU.from_columns(columns, header=original.header)
        cases.extend([
            run_case(tpf, "float64-defaults", {}),
            run_case(tpf, "float64-without-restored-trend", {"restore_trend": False}),
            run_case(tpf, "float64-protected-transit", {"cadence_mask": protected}),
        ])
        if mission == "TESS":
            cases.extend([
                run_case(tpf, "sparse-spline", {"sparse": True}),
                run_case(tpf, "monte-carlo-errors", {"propagate_errors": True}),
                run_case(tpf, "without-pca", {"pca_components": 0,
                    "pld_aperture_mask": "all", "pld_order": 1}),
                run_case(tpf, "third-order-reduced-pca", {"pca_components": 3,
                    "pld_aperture_mask": "all", "pld_order": 3}),
            ])
        output["datasets"].append(clean({
            "mission": mission, "width": tpf.shape[2], "height": tpf.shape[1],
            "time": tpf.time.value, "values": tpf.flux.value.flatten(),
            "errors": tpf.flux_err.value.flatten(),
            "pipelinePixels": np.flatnonzero(tpf.pipeline_mask), "cases": cases,
        }))
    high = dataset("TESS")
    high.hdu[1].data["FLUX"] += np.float32(1e7)
    case = run_case(high, "float32-high-baseline", {})
    mask = np.zeros(high.shape[1:], bool)
    mask.flat[case["aperturePixels"]] = True
    raw_flux = high.to_lightcurve(aperture_mask=mask).flux.value
    output["highBaseline"] = clean({
        "offset": 1e7, "rawFlux": raw_flux,
        "priorSigma": np.nanstd(raw_flux) * 10,
        "case": case,
    })
    destination = Path(__file__).with_name("pld-reference.json")
    destination.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Wrote {destination} ({destination.stat().st_size:,} bytes)")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
