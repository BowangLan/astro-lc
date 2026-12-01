"""Regenerate the full Sector 1 tutorial regression fixture using native Lightkurve.

Usage: apps/api/.venv/bin/python scripts/lightkurve-parity/generate-pi-mensae-tutorial.py /path/to/tess2018206045859-s0001-0000000261136679-0120-s_lc.fits
The input is downloaded separately from source.url in the generated JSON.
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import astropy
import astropy.units as u
import lightkurve as lk
import numpy as np

source = Path(sys.argv[1])
raw = source.read_bytes()
fixtures = Path(__file__).resolve().parents[2] / "apps/web/tests/fixtures"
filename = "tess2018206045859-s0001-0000000261136679-0120-s_lc.fits"
lc = lk.read(source)
flat = lc.flatten(window_length=1001)
masked = flat[(flat.time.value < 1346) | (flat.time.value > 1350)]
clipped = masked.remove_outliers(sigma=6)
folded = clipped.fold(period=6.27, epoch_time=1325.504)
binned = folded.bin(time_bin_size=5 * u.minute)
reference = {
    "source": {
        "filename": filename,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "url": f"https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/{filename}",
        "tutorial": "https://heasarc.gsfc.nasa.gov/docs/tess/HowToFindAnExoplanet-UserVersion.html",
    },
    "versions": {"lightkurve": lk.__version__, "astropy": astropy.__version__, "numpy": np.__version__},
    "expected": {
        "inputCount": len(lc),
        "retainedCount": len(clipped),
        "time": binned.time.value.tolist(),
        "flux": binned.flux.value.tolist(),
        "fluxError": binned.flux_err.value.tolist(),
    },
}
(fixtures / "pi-mensae-sector1-lc.fits.gz").write_bytes(gzip.compress(raw, mtime=0))
(fixtures / "pi-mensae-sector1-reference.json").write_text(json.dumps(reference, separators=(",", ":")) + "\n")
