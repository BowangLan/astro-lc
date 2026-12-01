"""Source-bound, offline Pi Mensae input shared by parity and benchmark preparation."""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "apps/web/tests/fixtures"
DATASET_ID = "pi-mensae-pdc-sector1"
QUALITY_BITMASK = 17087


def prepare_pi_mensae_dataset():
    import lightkurve as lk
    import numpy as np
    from astropy.io import fits

    path = FIXTURES / "pi-mensae-sector1-lc.fits.gz"
    reference = json.loads((FIXTURES / "pi-mensae-sector1-reference.json").read_text())
    compressed = path.read_bytes()
    raw = gzip.decompress(compressed)
    source_hash = hashlib.sha256(raw).hexdigest()
    if source_hash != reference["source"]["sha256"]:
        raise ValueError("Pi Mensae FITS differs from the pinned reference source SHA256.")
    with fits.open(path, memmap=False) as hdul:
        table = hdul[1].data
        observation_rows = np.flatnonzero(np.isfinite(table["TIME"]))
        rows = np.flatnonzero(np.isfinite(table["TIME"]) & np.isfinite(table["PDCSAP_FLUX"])
                              & ((table["QUALITY"] & QUALITY_BITMASK) == 0))
        # Studio sourceIndices address its finite-time observation, not raw FITS rows.
        source_indices = np.searchsorted(observation_rows, rows).astype(np.uint32)
        times = table["TIME"][rows].copy()
    native = lk.read(path, quality_bitmask=QUALITY_BITMASK, flux_column="pdcsap_flux")
    if not np.array_equal(times, native.time.value):
        raise ValueError("Native quality selection differs from the source-bound FITS row map.")
    native["source_index"] = source_indices

    def vector(values, dtype=None):
        values = np.asarray(values, dtype=dtype)
        return {"dtype": values.dtype.name, "byteOrder": values.dtype.byteorder,
                "values": [float(v) if np.isfinite(v) else None for v in values]}

    data = {
        "schemaVersion": 1, "id": DATASET_ID, "kind": "lightcurve", "mission": "TESS",
        "time": vector(native.time.value), "flux": vector(native.flux.value),
        "fluxError": vector(native.flux_err.value), "sourceIndices": vector(source_indices),
        "cadenceno": vector(native.cadenceno, np.int32), "unit": "e-/s", "targetId": 261136679,
        "timeMetadata": {"unit": "d", "format": native.time.format, "scale": native.time.scale, "referenceBjd": 2457000},
        "sourceFitsPath": str(path.resolve()),
        "provenance": {
            "sources": [{"id": DATASET_ID, "path": str(path.resolve()), "url": reference["source"]["url"],
                         "sha256": hashlib.sha256(compressed).hexdigest(), "fitsSha256": source_hash,
                         "origin": "checked-in-fixture"}],
            "selection": {"sourceSha256": source_hash, "selectionVersion": 1, "fluxColumn": "PDCSAP_FLUX",
                          "requestedCadences": "full-sector", "rows": rows.tolist()},
            "qualityPolicy": {"column": "QUALITY", "rejectBitmask": QUALITY_BITMASK},
        },
    }
    return data, native
