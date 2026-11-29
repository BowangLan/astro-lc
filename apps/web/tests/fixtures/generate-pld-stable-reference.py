"""Golden default K2 case with more source pixels than retained PCA vectors.

Unlike a rank-deficient full-PCA aperture, this tests the upstream default
multi-order calculation without promoting an arbitrary null-space vector.
"""

import hashlib
import inspect
import json
from pathlib import Path
import runpy
import warnings

import numpy as np
from astropy.io import fits
from lightkurve.targetpixelfile import KeplerTargetPixelFile, TargetPixelFileFactory


def main():
    shared = runpy.run_path(str(Path(__file__).with_name("generate-pld-reference.py")))
    pld = shared["pld_module"]
    for filename, expected in shared["EXPECTED_SOURCE_HASHES"].items():
        source = Path(inspect.getfile(pld)).parent / filename
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    count, width, height = 400, 9, 9
    time = 100 + np.arange(count) * 0.02
    rng = np.random.default_rng(813)
    source = [row * width + col for row in range(2, 7) for col in range(2, 7)]
    amplitudes = 0.015 * 0.75 ** np.arange(16)
    spatial = rng.normal(size=(len(source), 16))
    spatial -= spatial.mean(axis=0)
    spatial, _ = np.linalg.qr(spatial)
    background_spatial, _ = np.linalg.qr(rng.normal(size=(width * height, 16)))
    factory = TargetPixelFileFactory(count, height, width)
    for i, t in enumerate(time):
        features = np.sin(2 * np.pi * (np.arange(16) + 1) * i / count)
        background_features = np.cos(2 * np.pi * (np.arange(16) + 25) * i / count)
        background = 10 + np.arange(width * height) * 0.02
        background += background_spatial @ (background_features * 0.9 ** np.arange(16))
        signal = np.array(background)
        stellar = 10000 * (1 + 0.001 * np.sin(i * 0.012))
        if 180 <= i < 190:
            stellar *= 0.99
        fractions = 1 / len(source) + spatial @ (features * amplitudes)
        gains = 1 + np.linspace(-0.008, 0.008, len(source))
        signal[source] += stellar * fractions * gains
        signal += rng.normal(0, 1e-7, len(signal))
        image = signal.reshape(height, width)
        factory.add_cadence(i, flux=image, flux_err=np.ones_like(image) * 0.5,
                            header={"TSTART": t - 0.005, "TSTOP": t + 0.005})
    hdul = factory._hdulist(hdu0_keywords={"MISSION": "K2"},
                           ext_info={"1CRV5P": 0, "2CRV5P": 0})
    original = hdul[1]
    columns = [fits.Column(name=column.name, format=f"{width * height}D",
                          dim=f"({width},{height})", unit=column.unit,
                          array=original.data[column.name].astype(np.float64))
               if column.name in ["FLUX", "FLUX_ERR"] else column
               for column in original.columns]
    hdul[1] = fits.BinTableHDU.from_columns(columns, header=original.header)
    tpf = KeplerTargetPixelFile(hdul, quality_bitmask=0)
    # FITS float32 factory precision is promoted; fixture inputs exactly match
    # the values fed to Lightkurve. PCA remains rank > 16 in this aperture.
    cases = [shared["run_case"](tpf, "defaults", {})]
    cases.append(shared["run_case"](tpf, "without-restored-trend", {"restore_trend": False}))
    protected = [not 178 <= i < 192 for i in range(count)]
    cases.append(shared["run_case"](tpf, "protected-transit", {"cadence_mask": protected}))
    seed_differences = []
    for seed in [0, 1, 42, 100]:
        np.random.seed(seed)
        result = pld.PLDCorrector(tpf).correct()
        seed_differences.append(float(np.max(np.abs(result.flux.value - cases[0]["flux"]))))
    output = shared["clean"]({
        "upstreamRevision": shared["REVISION"],
        "referenceSeed": 42,
        "seedMaxDifferences": seed_differences,
        "mission": "K2", "width": width, "height": height,
        "time": tpf.time.value, "values": tpf.flux.value.flatten(),
        "errors": tpf.flux_err.value.flatten(),
        "pipelinePixels": np.flatnonzero(tpf.pipeline_mask), "cases": cases,
    })
    destination = Path(__file__).with_name("pld-stable-reference.json")
    destination.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Source pixels: {len(cases[0]['aperturePixels'])}")
    print(f"Upstream seed max differences: {seed_differences}")
    print(f"Wrote {destination}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
