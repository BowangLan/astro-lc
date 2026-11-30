"""Cache-only native regression for iterative clipping after spline refitting.

The default input is the real TESSCut dataset already downloaded for the parity
matrix. No searching or downloading occurs. The fixture preserves source float32
bytes and records whether the installed Astropy Quantity preserves model masks.
"""

import argparse
import base64
import importlib.metadata
import json
from pathlib import Path

import astropy.units as u
import lightkurve as lk
import numpy as np


def main():
    root = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=root / ".cache/lightkurve-parity")
    args = parser.parse_args()
    source = next(source for source in json.loads((args.cache / "datasets.json").read_text())["datasets"]
                  if source["id"] == "tess-cutout")
    tpf = lk.read(source["path"], quality_bitmask=0)
    np.random.seed(42)
    corrector = tpf.to_corrector("pld")
    output = corrector.correct(spline_n_knots=16)
    masked = np.ma.masked_array([1., 99., 4.], mask=[False, True, False])
    quantity = u.Quantity(masked, unit=u.electron / u.s)
    fixture = {
        "source": source["id"], "inputSha256": source["sha256"],
        "sourceUrl": source["url"], "seed": 42,
        "packages": {name: importlib.metadata.version(name) for name in ["lightkurve", "astropy", "numpy"]},
        "maskPropagation": {"maskedModelValues": masked.data.tolist(), "modelMask": masked.mask.tolist(),
                            "quantityHasMask": hasattr(quantity, "mask"), "quantityValues": quantity.value.tolist()},
        "mission": source["mission"], "width": tpf.shape[2], "height": tpf.shape[1],
        "time": tpf.time.value.tolist(), "pipelineMask": tpf.pipeline_mask.flatten().tolist(),
        "valuesBase64": base64.b64encode(tpf.flux.value.astype("<f4").tobytes()).decode(),
        "errorsBase64": base64.b64encode(tpf.flux_err.value.astype("<f4").tobytes()).decode(),
        "options": {"spline_n_knots": 16, "random_seed": 42},
        "clippedIndices": np.flatnonzero(corrector.outlier_mask).tolist(),
        "flux": output.flux.value.tolist(),
        "fluxError": output.flux_err.value.tolist(),
    }
    Path(__file__).with_name("pld-clipping-reference.json").write_text(json.dumps(fixture) + "\n")
    print(json.dumps({key: fixture[key] for key in ["source", "packages", "maskPropagation", "clippedIndices"]}, indent=2))


if __name__ == "__main__":
    main()
