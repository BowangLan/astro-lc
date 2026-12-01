"""The real Pi Mensae workload's source identity, native storage and validation contract."""

import copy
import importlib.util
import unittest
from pathlib import Path

import numpy as np

from benchmark_cases import BENCHMARK_CASES
from benchmark_validation import REQUIRED_FIELDS, validate_case_outputs
from pi_mensae_dataset import prepare_pi_mensae_dataset
from transit_reference import run_native_transit


class PiMensaeWorkloadTests(unittest.TestCase):
    def test_native_adapter_preserves_fits_byte_order_and_tutorial_result(self):
        module_path = Path(__file__).with_name("lightkurve-provider.py")
        spec = importlib.util.spec_from_file_location("native_provider_pi_test", module_path)
        provider = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(provider)
        data, native = prepare_pi_mensae_dataset()
        case = next(case for case in BENCHMARK_CASES if case["id"] == "transit-pi-mensae-tutorial")
        rebuilt = provider.lightcurve(data, preserve_dtype=True)
        # FITS >f4 must not silently become native-endian float32. SciPy's
        # savgol_filter dtype dispatch changes its intermediate precision.
        self.assertEqual(rebuilt.flux.dtype.str, native.flux.dtype.str)
        self.assertEqual(rebuilt.flux_err.dtype.str, native.flux_err.dtype.str)
        self.assertEqual(len(native), 18264)
        self.assertEqual(data["provenance"]["qualityPolicy"]["rejectBitmask"], 17087)
        self.assertEqual(data["sourceIndices"]["values"][0], 1)
        direct = run_native_transit(native, case["options"])
        callback, _ = provider.prepare_callable(data, case, validation=True)
        actual = callback()
        self.assertEqual(len(actual["clipped"]), 16169)
        self.assertEqual(len(actual["binned"]), 1806)
        np.testing.assert_array_equal(actual["binned"].flux.value, direct["binned"].flux.value)
        np.testing.assert_array_equal(actual["binned"].flux_err.value, direct["binned"].flux_err.value)
        fields = provider.canonical_output("workflow.transit", actual)["fields"]
        self.assertEqual(set(fields), REQUIRED_FIELDS["workflow.transit"])
        self.assertEqual(sum(fields["binned.counts"]), 16169)
        self.assertEqual(fields["binned.memberOffsets"][-1], 16169)

    def test_tutorial_policy_never_tolerates_wrong_period_counts_or_cadence_membership(self):
        case = next(case for case in BENCHMARK_CASES if case["id"] == "transit-pi-mensae-tutorial")
        fields = {name: [1.0] for name in REQUIRED_FIELDS["workflow.transit"]}
        reference = {"provider": {"id": "reference", "version": "test"}, "status": "ok",
                     "validationOutput": {"schemaVersion": 1, "fields": fields}}
        for field in ("period", "epoch", "folded.time", "binned.counts", "binned.memberSourceIndices", "binned.memberOffsets"):
            with self.subTest(field=field):
                other = copy.deepcopy(reference)
                other["provider"]["id"] = "actual"
                other["validationOutput"]["fields"][field][0] = float(np.nextafter(1.0, 2.0))
                self.assertEqual(validate_case_outputs(case, [reference, other], "reference")["status"], "mismatch")
        other = copy.deepcopy(reference)
        other["provider"]["id"] = "actual"
        del other["validationOutput"]["fields"]["binned.counts"]
        self.assertEqual(validate_case_outputs(case, [reference, other], "reference")["status"], "unavailable")
        other = copy.deepcopy(reference)
        other["provider"]["id"] = "actual"
        other["validationOutput"]["fields"]["binned.flux"][0] += 1e-8
        self.assertEqual(validate_case_outputs(case, [reference, other], "reference")["status"], "within-tolerance")
        self.assertEqual(validate_case_outputs(case, [reference, other], "reference", strict_exact=True)["status"], "mismatch")


if __name__ == "__main__":
    unittest.main()
