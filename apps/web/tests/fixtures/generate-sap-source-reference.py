"""Generate exact SAP source-precision fixtures with native Lightkurve.

Run from the repository root using apps/api/.venv/bin/python. No network/data
downloads are performed. Targets cancellation, even medians, source-float32
uncertainty arithmetic, and full-frame moment-reduction order.
"""

import json
import warnings
from pathlib import Path

import lightkurve as lk
import numpy as np
from astropy.io import fits
from lightkurve.targetpixelfile import KeplerTargetPixelFile, TargetPixelFileFactory


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return "NaN" if np.isnan(value) else "+Infinity" if value > 0 else "-Infinity"
    return value


def main():
    width, height, count = 5, 5, 6
    rng = np.random.default_rng(7123)
    values = np.asarray(rng.uniform(10, 10000, (count, height, width)), dtype=np.float32)
    values[0].flat[[6, 7, 8, 9]] = [1e8, 1, 1, -1e8]
    values[1, 1, 1] = np.nan
    values[2] *= np.float32(1e5)
    errors = np.sqrt(np.abs(values)).astype(np.float32) / np.float32(10)
    pipeline = np.zeros((height, width), dtype=bool)
    pipeline.flat[[6, 7, 8, 9, 11, 12, 13]] = True
    factory = TargetPixelFileFactory(count, height, width)
    for index in range(count):
        factory.add_cadence(index, flux=values[index], flux_err=errors[index],
                            header={"TSTART": 100 + index * 0.02, "TSTOP": 100.01 + index * 0.02})
    output = {"lightkurveVersion": lk.__version__, "numpyVersion": np.__version__, "datasets": []}
    for storage in ["float32", "float64"]:
        hdul = factory._hdulist(hdu0_keywords={"MISSION": "Kepler"},
                               ext_info={"1CRV5P": 101, "2CRV5P": 203})
        hdul[2].data = np.asarray(pipeline, dtype=np.int32) * 2
        if storage == "float64":
            original = hdul[1]
            columns = [fits.Column(name=c.name, format="25D", dim="(5,5)", unit=c.unit,
                                   array=original.data[c.name].astype(np.float64))
                       if c.name in ["FLUX", "FLUX_ERR"] else c for c in original.columns]
            hdul[1] = fits.BinTableHDU.from_columns(columns, header=original.header)
        tpf = KeplerTargetPixelFile(hdul, quality_bitmask=0)
        cases = []
        for aperture in ["pipeline", "threshold", "all", "background"]:
            for method in ["sum", "mean", "median"]:
                lc = tpf.to_lightcurve(aperture_mask=aperture, flux_method=method)
                cases.append({"aperture": aperture, "method": method, "flux": lc.flux.value,
                              "fluxError": lc.flux_err.value, "centroidCol": lc.centroid_col.value,
                              "centroidRow": lc.centroid_row.value})
        output["datasets"].append({"storage": storage, "width": width, "height": height,
                                   "time": tpf.time.value, "values": tpf.flux.value.flatten(),
                                   "errors": tpf.flux_err.value.flatten(),
                                   "column": tpf.column, "row": tpf.row,
                                   "pipelineMask": pipeline.flatten(), "cases": cases})
    destination = Path(__file__).with_name("sap-source-reference.json")
    destination.write_text(json.dumps(clean(output), separators=(",", ":"), allow_nan=False) + "\n")
    print(destination)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
