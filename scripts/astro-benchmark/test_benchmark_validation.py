"""Comparator contract tests; no parameter sweep or scientific reference fixtures."""

import math
import unittest

from benchmark_validation import (
    CASE_VALIDATION_POLICIES,
    compare_fields,
    compare_fields_with_policy,
    normalize_validation_policy,
    validate_case_outputs,
    validation_fields,
)


class ExactOutputTests(unittest.TestCase):
    def test_comparison_has_no_tolerance_rounding_or_dtype_requirement(self):
        self.assertEqual(compare_fields({"flux": [1, 2.0]}, {"flux": [1.0, 2]}), [])
        differences = compare_fields({"flux": [1.0]}, {"flux": [math.nextafter(1, math.inf)]})
        self.assertEqual(differences[0]["mismatchCount"], 1)

    def test_special_values_and_signed_zero_are_preserved(self):
        values = {"flux": ["NaN", "+Infinity", "-Infinity", "-0", 0]}
        self.assertEqual(compare_fields(values, values), [])
        different = compare_fields(values, {"flux": ["NaN", "-Infinity", "+Infinity", 0, "-0"]})
        self.assertEqual(different[0]["mismatchCount"], 4)
        self.assertFalse(compare_fields({"flux": [-0.0]}, {"flux": [0.0]}) == [])

    def test_missing_fields_lengths_and_first_index_are_reported(self):
        differences = compare_fields({"flux": [1, 2], "fluxError": [3]}, {"flux": [1]})
        self.assertEqual(differences[0]["kind"], "length")
        self.assertEqual(differences[0]["firstMismatch"], {"index": 1, "referenceValue": 2, "actualValue": "<missing>"})
        self.assertEqual(differences[1]["missingFrom"], "provider")
        self.assertEqual(compare_fields({"flux": [1]}, {"flux": [1], "extra": [2]})[0]["missingFrom"], "reference")

    def test_malformed_or_incomplete_outputs_cannot_pass(self):
        for fields in [{}, {"mask": []}, {"mask": [None]}, {"mask": [True]}, {"mask": [float("nan")]}, {"mask": ["other"]}]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validation_fields({"status": "ok", "validationOutput": {"schemaVersion": 1, "fields": fields}}, "lightcurve.outliers")
        with self.assertRaisesRegex(ValueError, "fluxError"):
            validation_fields({"status": "ok", "validationOutput": {"schemaVersion": 1, "fields": {"flux": [1]}}}, "correctors.pld")

    def test_reference_failure_and_unknown_operation_are_unavailable(self):
        reference = {"provider": {"id": "reference", "version": "1"}, "status": "error", "error": "broken"}
        other = {"provider": {"id": "other", "version": "2"}, "status": "ok",
                 "validationOutput": {"schemaVersion": 1, "fields": {"mask": [0]}}}
        result = validate_case_outputs({"id": "one", "operation": "lightcurve.outliers"}, [reference, other], "reference")
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("Reference reference unavailable", other["validation"]["reason"])
        with self.assertRaisesRegex(ValueError, "No scientific output contract"):
            validation_fields(other, "future.operation")

    def test_tolerance_policy_allows_bounded_drift_and_keeps_other_fields_exact(self):
        policy = {"mode": "tolerance", "fieldTolerances": {"power": {"rtol": 1e-12, "atol": 1e-13}}}
        # Exact values remain exact (no toleratedFields recorded).
        diffs, tolerated, skipped = compare_fields_with_policy({"period": [1.0], "power": [2.0]}, {"period": [1.0], "power": [2.0]}, policy)
        self.assertEqual((diffs, tolerated, skipped), ([], [], []))
        # Small drift in power passes with stats; 1-ULP drift in unlisted period still fails.
        diffs, tolerated, _ = compare_fields_with_policy({"period": [1.0], "power": [2.0]}, {"period": [1.0], "power": [2.0 + 1e-12]}, policy)
        self.assertEqual(diffs, [])
        self.assertEqual(tolerated[0]["field"], "validationOutput.fields.power")
        self.assertEqual(tolerated[0]["differingCount"], 1)
        diffs, _, _ = compare_fields_with_policy({"period": [1.0], "power": [2.0]}, {"period": [math.nextafter(1.0, math.inf)], "power": [2.0]}, policy)
        self.assertEqual(diffs[0]["field"], "validationOutput.fields.period")
        # Exceeding power tolerance fails and reports tolerance + max diffs.
        diffs, _, _ = compare_fields_with_policy({"period": [1.0], "power": [2.0]}, {"period": [1.0], "power": [2.0 + 1e-9]}, policy)
        self.assertEqual(diffs[0]["field"], "validationOutput.fields.power")
        self.assertEqual(diffs[0]["tolerance"], {"rtol": 1e-12, "atol": 1e-13})
        self.assertGreater(diffs[0]["maxAbsDiff"], 0)

    def test_tolerance_mode_never_accepts_nonfinite_mismatches_but_allows_signed_zero(self):
        policy = {"mode": "tolerance", "fieldTolerances": {"flux": {"rtol": 1e-6, "atol": 1e-6}}}
        diffs, tolerated, _ = compare_fields_with_policy({"flux": ["-0", "NaN", "+Infinity"]}, {"flux": [0, "NaN", "+Infinity"]}, policy)
        self.assertEqual(diffs, [])
        self.assertEqual(tolerated[0]["differingCount"], 1)
        for bad in [["NaN", "NaN", "+Infinity"], [0, 0, "+Infinity"], [0, "NaN", "-Infinity"]]:
            diffs, _, _ = compare_fields_with_policy({"flux": [0, "NaN", "+Infinity"]}, {"flux": bad}, policy)
            self.assertEqual(len(diffs), 1)
            self.assertTrue(diffs[0]["nonfiniteMismatch"])
            self.assertNotIn("maxAbsDiff", diffs[0])
            self.assertNotIn("maxRelDiff", diffs[0])
        length_diffs, _, _ = compare_fields_with_policy({"flux": [1.0, 2.0]}, {"flux": [1.0]}, policy)
        self.assertEqual(length_diffs[0]["kind"], "length")
        self.assertNotIn("maxAbsDiff", length_diffs[0])

    def test_optional_field_skipped_when_one_sided_but_checked_when_present_on_both(self):
        policy = {
            "mode": "tolerance",
            "fieldTolerances": {"flux": {"rtol": 1e-6, "atol": 1e-2}, "fluxError": {"rtol": 1e-5, "atol": 1e-2}},
            "optionalFields": ["fluxError"],
        }
        diffs, tolerated, skipped = compare_fields_with_policy({"flux": [100.0]}, {"flux": [100.0], "fluxError": [1.0]}, policy)
        self.assertEqual((diffs, tolerated), ([], []))
        self.assertEqual(skipped, [{"field": "validationOutput.fields.fluxError", "missingFrom": "reference"}])
        # Present on both sides -> compared using its tolerance.
        diffs, _, skipped = compare_fields_with_policy({"flux": [100.0], "fluxError": [1.0]}, {"flux": [100.0], "fluxError": [5.0]}, policy)
        self.assertEqual(skipped, [])
        self.assertEqual(diffs[0]["field"], "validationOutput.fields.fluxError")

    def test_strict_exact_overrides_case_tolerance_and_optional_fields(self):
        reference = {"provider": {"id": "lightkurve", "version": "2.6.0"}, "status": "ok",
                     "validationOutput": {"schemaVersion": 1, "fields": {"flux": [60000.0]}}}
        other = {"provider": {"id": "typescript", "version": "ts-1"}, "status": "ok",
                 "validationOutput": {"schemaVersion": 1, "fields": {"flux": [60000.001], "fluxError": [12.0]}}}
        case = {"id": "prf-kepler-powell8", "operation": "photometry.prf"}
        tolerant = validate_case_outputs(case, [reference, other], "lightkurve", strict_exact=False)
        self.assertEqual(tolerant["status"], "within-tolerance")
        self.assertEqual(other["validation"]["status"], "within-tolerance")
        strict = validate_case_outputs(case, [reference, other], "lightkurve", strict_exact=True)
        self.assertEqual(strict["status"], "mismatch")
        self.assertEqual(len(other["validation"]["differences"]), 2)

    def test_invalid_validation_policies_are_rejected(self):
        for bad in [
            "exact",
            {"mode": "approximate"},
            {"mode": "exact", "fieldTolerances": {"flux": {"rtol": 1e-6}}},
            {"mode": "exact", "optionalFields": ["fluxError"]},
            {"mode": "tolerance", "fieldTolerances": {"flux": {"rtol": -1}}},
            {"mode": "tolerance", "fieldTolerances": {"flux": {"atol": float("nan")}}},
            {"mode": "tolerance", "fieldTolerances": {"flux": {"rtol": True}}},
            {"mode": "tolerance", "optionalFields": [""]},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_validation_policy(bad)
        for case_id, policy in CASE_VALIDATION_POLICIES.items():
            with self.subTest(case_id=case_id):
                normalized = normalize_validation_policy(policy)
                self.assertEqual(normalized["mode"], "tolerance")


if __name__ == "__main__":
    unittest.main()
