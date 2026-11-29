"""Acquire each locked product once, then make identical FITS inputs for both runtimes.

Offline by default. --download permits missing downloads; --import ID=PATH reuses
an existing file. Raw and derived files have SHA-256 receipts. No archive search
is needed: products.json records the selected archive identities.
"""

import argparse
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("products.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--import", dest="imports", action="append", default=[])
    parser.add_argument("--cadences", type=int, default=512)
    parser.add_argument("--selection", choices=["finite", "raw"], default="finite")
    args = parser.parse_args()
    if args.cadences < 1:
        parser.error("--cadences must be positive")
    imports = dict(item.split("=", 1) for item in args.imports)
    products = json.loads(MANIFEST.read_text())["products"]
    unknown = imports.keys() - {p["id"] for p in products}
    if unknown:
        parser.error(f"Unknown import ids: {unknown}")
    datasets = []
    for product in products:
        raw = args.cache / "raw" / product["filename"]
        raw.parent.mkdir(parents=True, exist_ok=True)
        receipt = raw.with_name(raw.name + ".json")
        if not raw.exists():
            if product["id"] in imports:
                shutil.copyfile(imports[product["id"]], raw)
                origin = "import"
            elif args.download:
                print(f"Download {product['id']}: {product['url']}", flush=True)
                response = requests.get(product["url"], timeout=(15, 180))
                response.raise_for_status()
                content = response.content
                if product.get("zip"):
                    with zipfile.ZipFile(io.BytesIO(content)) as archive:
                        names = [n for n in archive.namelist() if n.endswith(".fits")]
                        if len(names) != 1:
                            raise ValueError(f"Expected one FITS cutout, got {names}")
                        content = archive.read(names[0])
                temporary = raw.with_name(raw.name + ".partial")
                temporary.write_bytes(content)
                with fits.open(temporary) as hdul:
                    hdul.verify("exception")
                temporary.replace(raw)
                origin = "download"
            else:
                raise FileNotFoundError(f"Missing {raw}; use --import or --download")
            write_json(receipt, {"url": product["url"], "sha256": digest(raw), "origin": origin})
        raw_hash = digest(raw)
        if not receipt.exists() or json.loads(receipt.read_text())["sha256"] != raw_hash:
            raise ValueError(f"Missing/mismatched cache receipt: {raw}")
        if product.get("sha256") and product["sha256"] != raw_hash:
            raise ValueError(f"Locked product hash mismatch: {raw}")
        with fits.open(raw, memmap=False) as hdul:
            science_hash = hashlib.sha256(b"".join(
                hdu.data.tobytes() for hdu in hdul[1:] if hdu.data is not None
            )).hexdigest()
        if product.get("scienceSha256") and product["scienceSha256"] != science_hash:
            raise ValueError(f"Locked FITS data hash mismatch: {raw}")
        selected = args.cache / "inputs" / f"{product['id']}-{args.selection}-{args.cadences}.fits"
        selected.parent.mkdir(parents=True, exist_ok=True)
        selected_receipt = selected.with_suffix(".json")
        selection_key = {"rawSha256": raw_hash, "cadences": args.cadences,
                         "selection": args.selection, "selectionVersion": 2}
        if not selected.exists():
            with fits.open(raw, memmap=False) as hdul:
                # Same policy as extractObservation(): finite TIME, stable ascending order.
                times = hdul[1].data["TIME"]
                valid = np.isfinite(times)
                data = hdul[1].data
                if args.selection == "finite":
                    # Explicit common remove_nans pre-processing, written into
                    # the shared FITS input, never applied to oracle output.
                    if product["kind"] == "tpf":
                        pixels = data["FLUX"]
                        valid &= np.any(np.isfinite(pixels) & (pixels != 0), axis=(1, 2))
                    else:
                        for name in ["SAP_FLUX", "PDCSAP_FLUX", "KSPSAP_FLUX"]:
                            if name in data.names:
                                valid &= np.isfinite(data[name])
                                if name + "_ERR" in data.names:
                                    valid &= np.isfinite(data[name + "_ERR"]) & (data[name + "_ERR"] > 0)
                        for name in ["MOM_CENTR1", "MOM_CENTR2"]:
                            if name in data.names:
                                valid &= np.isfinite(data[name])
                indices = np.flatnonzero(valid)
                if not len(indices):
                    raise ValueError(f"No eligible cadences: {product['id']}")
                indices = indices[np.argsort(times[indices], kind="stable")]
                indices = indices[np.linspace(0, len(indices) - 1,
                                              min(len(indices), args.cadences), dtype=int)]
                hdul[1].data = hdul[1].data[indices]
                hdul.writeto(selected, checksum=True)
            write_json(selected_receipt, {**selection_key, "sha256": digest(selected),
                                         "originalRows": indices.tolist()})
        saved = json.loads(selected_receipt.read_text())
        if any(saved[k] != v for k, v in selection_key.items()) or saved["sha256"] != digest(selected):
            raise ValueError(f"Stale derived input: {selected}; choose a new cache directory")
        with fits.open(selected) as hdul:
            row_count = len(hdul[1].data)
        datasets.append({**product, "path": str(selected.resolve()), "sha256": saved["sha256"],
                         "rawSha256": raw_hash, "rowCount": row_count,
                         "selection": args.selection,
                         "originalRows": saved["originalRows"]})
        print(f"Cached {product['id']}: {row_count} cadences, {saved['sha256']}", flush=True)
    write_json(args.cache / "datasets.json", {"schemaVersion": 1, "datasets": datasets})


if __name__ == "__main__":
    main()
