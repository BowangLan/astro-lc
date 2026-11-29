"""Guard against closing a numerical failure with an unsupported explanation."""

import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("parity_triage", Path(__file__).with_name("triage.py"))
triage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(triage)


def comparison(value=True):
    return {"exact": value}


def sff_proof(grid=False):
    fit = {key: comparison() for key in ("normal", "target", "design", "flux", "errors", "priorMu", "priorSigma", "coefficients")}
    controls = {"dgesv": comparison(), "dgetrsWithDgesvFactors": comparison(), "dgetrfThenDgetrs": comparison(False)}
    return {
        "earliestDivergence": "frontend-cadence-grid" if grid else "none",
        "firstFit": fit, "lastFit": copy.deepcopy(fit),
        "nativeArrayOracleExact": True, "iterationMasksExact": True,
        "iterationCoefficientsExact": True,
        "iterationCoefficients": [{"iteration": i, "comparison": comparison()} for i in range(2)],
        "modelWithNativeCoefficients": {"full": comparison(), "finalFlux": comparison(), "components": [{"comparison": comparison()}]},
        "nativeCoefficientReplay": {"flux": comparison(), "fitMask": comparison(), "iterations": 2, "coefficientSubstitutionRequired": False},
        "firstFitSolverControls": controls, "solverControls": {"F": controls},
        "frontendCadenceGridSkip": grid,
        "originalCadenceCount": 512, "nativeCadenceCount": 510 if grid else 512,
    }


class TriageContract(unittest.TestCase):
    def test_exact_sff_coefficients_close_numerics(self):
        self.assertIsNone(triage.sff_evidence(sff_proof()))
        self.assertIsNone(triage.sff_evidence(sff_proof(True)))

    def test_coefficient_summary_cannot_hide_a_differing_iteration(self):
        row = sff_proof()
        row["iterationCoefficients"][1]["comparison"]["exact"] = False
        self.assertIsNotNone(triage.sff_evidence(row))

    def test_model_and_substitution_receipts_must_close(self):
        for property_name in ("model", "substitution"):
            row = sff_proof()
            if property_name == "model":
                row["modelWithNativeCoefficients"]["finalFlux"]["exact"] = False
            else:
                row["nativeCoefficientReplay"]["coefficientSubstitutionRequired"] = True
            self.assertIsNotNone(triage.sff_evidence(row))

    def test_first_and_last_coefficient_aliases_must_match(self):
        for name in ("firstFit", "lastFit"):
            row = sff_proof()
            row[name]["coefficients"]["exact"] = False
            self.assertIsNotNone(triage.sff_evidence(row))

    def test_shape_binding_checks_actual_retained_values_and_native_iteration_count(self):
        inputs = {"time": [1, 2, 3, 4], "flux": [10, 11, 12, 13], "fluxError": [1, 1, 1, 1],
                  "centroidCol": [0, "NaN", 2, 3], "centroidRow": [0, 1, 2, 3]}
        native = {"time": [1, 3, 4], "nativeFlux": [20, 22, 23],
                  "iterations": [{"coefficientValues": [0, 1]}, {"coefficientValues": [2, 3]}]}
        reference = {"time": native["time"], "flux": native["nativeFlux"]}
        actual = {"type": "result", "flux": [20, "NaN", 22, 23]}
        row = sff_proof(True)
        for i, item in enumerate(row["iterationCoefficients"]):
            item["comparison"].update(actualLength=2, expectedLength=2)
        row["firstFit"].update(iteration=0, coefficients=row["iterationCoefficients"][0]["comparison"])
        row["lastFit"].update(iteration=1, coefficients=row["iterationCoefficients"][1]["comparison"])
        self.assertIsNone(triage.sff_actual_binding(row, inputs, native, actual, reference))
        corrupted = copy.deepcopy(actual)
        corrupted["flux"][2] += 1
        self.assertIsNotNone(triage.sff_actual_binding(row, inputs, native, corrupted, reference))
        corrupted = copy.deepcopy(actual)
        corrupted["flux"][1] = 100
        self.assertIsNotNone(triage.sff_actual_binding(row, inputs, native, corrupted, reference))
        truncated = copy.deepcopy(row)
        truncated["iterationCoefficients"] = truncated["iterationCoefficients"][:1]
        truncated["nativeCoefficientReplay"]["iterations"] = 1
        self.assertIsNotNone(triage.sff_actual_binding(truncated, inputs, native, actual, reference))
        reordered = copy.deepcopy(reference)
        reordered["time"] = list(reversed(reordered["time"]))
        self.assertIsNotNone(triage.sff_actual_binding(row, inputs, native, actual, reordered))

    def test_type_difference_requires_exact_executed_frontend_replay(self):
        algorithm = {"status": "exact", "config": {}, "method": "sff"}
        worker = {"status": "mismatch", "time": comparison()}
        paths = ["FluxSeries[name=SAP_FLUX].flux"]
        self.assertEqual(triage.classify(algorithm, worker, None, paths), "unresolved-frontend")
        self.assertEqual(triage.classify(algorithm, worker, None, paths, True), "skipped-frontend-input-precision")
        self.assertEqual(triage.classify(algorithm, worker, None, [], True), "unresolved-frontend")

    def test_grid_exception_does_not_hide_unfixed_retained_numerics(self):
        algorithm = {"status": "mismatch", "method": "sff", "config": {},
                     "time": {"actualLength": 512, "expectedLength": 510},
                     "flux": {"actualLength": 512, "expectedLength": 510}}
        worker = {"status": "mismatch"}
        row = sff_proof(True)
        self.assertEqual(triage.classify(algorithm, worker, row), "skipped-frontend-shape")
        row["iterationCoefficientsExact"] = False
        row["earliestDivergence"] = "linear-solve"
        self.assertEqual(triage.classify(algorithm, worker, row), "unresolved-algorithm")

    def test_identifying_a_native_kernel_does_not_close_a_mismatch(self):
        algorithm = {"status": "mismatch", "method": "pld", "config": {}}
        proof = {"firstDivergentStage": "pca:background"}
        self.assertEqual(triage.classify(algorithm, {"status": "mismatch"}, proof), "unresolved-algorithm")

    def test_complete_coverage_rejects_filters_and_duplicates(self):
        for rows in ([{"id": "a"}], [{"id": "a"}, {"id": "a"}]):
            with self.assertRaises(ValueError):
                triage.unique_cases({"results": rows}, {"a", "b"}, "test report")

    def test_unsupported_status_must_match_enumerated_availability(self):
        for available, status in ((True, "unsupported-source"), (False, "mismatch")):
            with self.assertRaises(ValueError):
                triage.require_availability({"id": "a", "status": status}, {"available": available})
        triage.require_availability({"id": "a", "status": "exact"}, {"available": True})
        triage.require_availability({"id": "a", "status": "unsupported-source"}, {"available": False})

    def test_raw_exact_status_and_metrics_must_match_cached_flux(self):
        row = {"id": "a", "status": "exact", "flux": {"exact": True, "actualLength": 2, "expectedLength": 2},
               "time": {"exact": True, "actualLength": 2, "expectedLength": 2}}
        reference = {"flux": [1, 2], "time": [10, 20]}
        actual = {"type": "result", "flux": [1, 2]}
        triage.validate_comparison_receipt(row, actual, reference)
        for corrupted in ({"type": "result", "flux": [1, 3]}, {"type": "result", "flux": [1]}):
            with self.assertRaises(ValueError):
                triage.validate_comparison_receipt(row, corrupted, reference)
        corrupted = copy.deepcopy(row)
        corrupted["status"] = "mismatch"
        with self.assertRaises(ValueError):
            triage.validate_comparison_receipt(corrupted, actual, reference)
        with self.assertRaises(ValueError):
            triage.validate_comparison_receipt({"id": "a", "status": "app-error", "appError": "zero pixels"},
                                              {"type": "error", "message": "a different failure"}, reference)


if __name__ == "__main__":
    unittest.main()
