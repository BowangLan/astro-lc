"""Actual standalone Rust fold→bin adapter against uncollapsed Lightkurve TimeDelta.

The raw-bin suite is separate: these checks must traverse provider preparation,
which retains native fold parts rather than replacing them with exported f64 days.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import astropy
import astropy.units as u
import lightkurve as lk
import numpy as np

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK))
from pi_mensae_dataset import prepare_pi_mensae_dataset
from prepare_data import ROOT, digest, vector
from transit_reference import native_bin_columns

EVIDENCE = []


class BinProviderParityTests(unittest.TestCase):
    def compare(self, data, period, epoch, width, label):
        def values(field):
            return np.asarray([np.nan if v is None else v for v in data[field]["values"]], dtype=float)
        time, flux = values("time"), values("flux")
        errors = values("fluxError") if data.get("fluxError") else None
        source = np.asarray(data["sourceIndices"]["values"], dtype=np.uint32)
        options = {"period": period, "epoch": epoch, "binSize": width}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps(data, allow_nan=False))
            input_hash = digest(path)
            request = {"schemaVersion": 1, "case": {"id": label, "datasetId": data["id"],
                       "operation": "lightcurve.bin", "options": options}, "datasetPath": str(path),
                       "warmup": 0, "samples": 1, "minSampleMs": 0, "maxBatchIterations": 1}
            result = subprocess.run([str(ROOT / "target/release/astro-benchmark-rust")],
                                    input=json.dumps(request), text=True, capture_output=True,
                                    check=True, timeout=60, cwd=ROOT)
        response = json.loads(result.stdout)
        self.assertEqual(response["status"], "ok", response)
        self.assertNotIn("validationError", response)
        actual = response["validationOutput"]["fields"]
        curve = lk.LightCurve(time=time, flux=flux, flux_err=errors, time_format="bkjd")
        curve["source_index"] = source
        folded = curve.fold(period=period, epoch_time=epoch)
        binned = folded.bin(time_bin_size=width * u.day)
        expected = native_bin_columns(folded, binned)
        self.assertEqual(set(actual), set(expected))
        statuses = {}
        for field, value in expected.items():
            expected_values = np.asarray(getattr(value, "value", value), dtype=float)
            actual_values = np.asarray(actual[field], dtype=float)
            if field in {"flux", "fluxError"}:
                np.testing.assert_allclose(actual_values, expected_values, rtol=2e-13, atol=1e-12, err_msg=field)
                statuses[field] = "within-tolerance"
            else:
                np.testing.assert_array_equal(actual_values, expected_values, err_msg=field)
                statuses[field] = "exact"
        EVIDENCE.append({"label": label, "inputRows": len(time), "inputSha256": input_hash,
                         "options": options, "bins": len(binned), "fields": statuses})
        return folded, actual

    def test_full_pi_mensae_preserves_native_midpoints(self):
        data, _ = prepare_pi_mensae_dataset()
        for width in (5 / 1440, .1, .5):
            with self.subTest(width=width):
                self.compare(data, 6.27, 1325.504, width, f"pi-mensae:{width}")

    def test_exported_phase_ties_keep_native_parts_and_sort_order(self):
        # Both phase values round to -1.3563826759109645. Their private
        # TimeDelta low parts differ, so collapsing would reduce a tiny-width
        # multi-bin reference to one bin and reverse native source ordering.
        for reverse in (False, True):
            time = [-0.25638267591096436, -0.2563826759109644]
            flux, errors, source = [1., 2.], [.1, .2], [7, 8]
            if reverse:
                time.reverse(); flux.reverse(); errors.reverse(); source.reverse()
            data = {"id": "phase-ties", "kind": "lightcurve", "time": vector(time),
                    "flux": vector(flux), "fluxError": vector(errors),
                    "sourceIndices": {"dtype": "uint32", "values": source}}
            for width in (5e-17, 1e-16, .1):
                with self.subTest(reverse=reverse, width=width):
                    folded, actual = self.compare(data, 2.713, 1.1, width, f"phase-ties:{reverse}:{width}")
                    np.testing.assert_array_equal(folded.time.value, [-1.3563826759109645] * 2)
                    self.assertEqual(actual["memberSourceIndices"], [8., 7.])
                    if width < 1e-15:
                        self.assertGreater(len(actual["time"]), 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    args, rest = parser.parse_known_args()
    started = datetime.now(timezone.utc).isoformat()
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report and result.wasSuccessful():
        report = {"schemaVersion": 1, "startedAt": started, "completedAt": datetime.now(timezone.utc).isoformat(),
                  "scope": "standalone Rust provider lightcurve.bin; native fold precision retained in untimed typed prepared state; actual bin execution borrows resident prepared fold",
                  "environment": {"lightkurve": lk.__version__, "astropy": astropy.__version__, "numpy": np.__version__},
                  "providerBinarySha256": digest(ROOT / "target/release/astro-benchmark-rust"),
                  "sourceSha256": {str(path.relative_to(ROOT)): digest(path) for path in [
                      ROOT / "crates/astro-lightcurve/src/bin.rs", ROOT / "crates/astro-lightcurve/src/fold_input.rs",
                      BENCHMARK / "rust-provider/src/protocol.rs", BENCHMARK / "rust-provider/src/ops/bin.rs", Path(__file__)]},
                  "cases": EVIDENCE}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
