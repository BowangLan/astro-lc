"""Native adapter protocol/build contracts; these tests do not require a compiler."""
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from benchmark_validation import REQUIRED_FIELDS, validation_fields
from build_native import build_targets

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("native_transit_python_provider", HERE / "python-fast-provider/provider.py")
provider = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provider)


class TransitProviderContracts(unittest.TestCase):
    def test_canonical_output_keeps_all_stage_columns_and_exact_membership(self):
        curve = {"time": [-0.0, 1.0], "flux": [1.0, math.nan], "fluxError": [0.1, 0.2], "sourceIndices": [99, 30]}
        output = {stage: dict(curve) for stage in ("flattened", "masked", "clipped", "folded")}
        output["folded"].update(originalTime=[10.0, 20.0], period=6.27, epoch=1325.504)
        output["binned"] = {"time": [0.5], "flux": [1.0], "fluxError": [0.1], "counts": [2],
                            "memberOffsets": [0, 2], "memberSourceIndices": [99, 30], "binStart": -0.0, "binSize": 1.0}
        canonical = provider.canonical_output("workflow.transit", output)
        fields = validation_fields({"status": "ok", "validationOutput": canonical}, "workflow.transit")
        self.assertEqual(set(fields), REQUIRED_FIELDS["workflow.transit"])
        self.assertEqual(fields["flattened.time"], ["-0", 1.0])
        self.assertEqual(fields["clipped.flux"], [1.0, "NaN"])
        self.assertEqual(fields["folded.originalTime"], [10.0, 20.0])
        self.assertEqual(fields["binned.memberSourceIndices"], [99, 30])
        self.assertEqual(fields["binned.memberOffsets"], [0, 2])
        self.assertEqual(fields["period"], [6.27])
        self.assertEqual(provider.summarize_output("workflow.transit", output)["samples"], 1)
        del canonical["fields"]["clipped.sourceIndices"]
        with self.assertRaisesRegex(ValueError, "clipped.sourceIndices"):
            validation_fields({"status": "ok", "validationOutput": canonical}, "workflow.transit")

    def test_provider_rejects_python_kernel_labeled_native(self):
        fake = types.ModuleType("transit_core")
        fake.transit_from_flattened_core = lambda: None
        with patch.dict(sys.modules, {"transit_core": fake}), patch.dict("os.environ", {"FAST_ANYTHING_DISABLE": ""}):
            with self.assertRaisesRegex(RuntimeError, "Native extension for transit is unavailable"):
                provider.load_op_module("transit", "transit_core")

    def test_transit_build_expands_existing_extensions_without_duplicate_builds(self):
        self.assertEqual(build_targets(["transit"]), ["flatten", "bin"])
        self.assertEqual(build_targets(["bin", "transit", "flatten"]), ["bin", "flatten"])


if __name__ == "__main__":
    unittest.main()
