"""Export native input precision for algorithm-only tests, without frontend decoding.

This is an independent input adapter, not an oracle result transformation.
Input SHA-256 and adapter version key cached exports; no searches or downloads.
"""

import argparse
import json
from pathlib import Path

import lightkurve as lk
import numpy as np
from astropy.io import fits

from reference import ROOT, sha, write_json


def array(value):
    values = np.asarray(value)
    return {"storage": "float32" if values.dtype.itemsize == 4 else "float64",
            "values": values.ravel()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--suite", choices=["smoke", "workflows"], default="workflows")
    args = parser.parse_args()
    plan = json.loads((args.cache / args.suite / "plan.json").read_text())
    directory = args.cache / "library-inputs"
    directory.mkdir(parents=True, exist_ok=True)
    for source in plan["sources"]:
        if sha(Path(source["path"]).read_bytes()) != source["sha256"]:
            raise ValueError(f"Input checksum mismatch: {source['id']}")
        destination = directory / f"{source['sha256']}-v1.json"
        if destination.exists():
            continue
        with fits.open(source["path"], memmap=False) as hdul:
            table = hdul[1].data
            output = {"sourceSha256": source["sha256"], "adapterVersion": 1,
                      "series": {name: {"flux": array(table[name]),
                                          "fluxError": array(table[name + "_ERR"]) if name + "_ERR" in table.names else None}
                                 for name in source["seriesNames"] if name in table.names}}
            if source["kind"] == "tpf":
                tpf = lk.read(source["path"], quality_bitmask=0)
                output["pixelFrames"] = {"values": array(tpf.flux.value),
                                         "errors": array(tpf.flux_err.value)}
            write_json(destination, output)
        print(f"Exported native input precision: {source['id']}", flush=True)


if __name__ == "__main__":
    main()
