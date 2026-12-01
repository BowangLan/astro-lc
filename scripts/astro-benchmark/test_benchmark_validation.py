"""Comparator contract tests; no parameter sweep or scientific reference fixtures."""

import math
import unittest

from benchmark_validation import compare_fields, validate_case_outputs, validation_fields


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


if __name__ == "__main__":
    unittest.main()
