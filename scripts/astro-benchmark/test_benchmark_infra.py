"""Infrastructure tests use tiny temporary fake providers, never scientific parity assertions."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import benchmark
from benchmark_timing import measure_benchmark, summarize_benchmark


STUB_PROVIDER = r'''
import json, math, os, sys, time
request=json.load(sys.stdin)
mode=sys.argv[1]
if mode == "timeout":
    time.sleep(10)
base={"schemaVersion":1,"provider":{"id":mode,"version":"test-1","runtime":"python"},"caseId":request["case"]["id"]}
if mode == "reported-error":
    print(json.dumps({**base,"status":"error","error":"real algorithm failure detail"}))
    raise SystemExit(2)
if mode == "unsupported":
    print(json.dumps({**base,"status":"unsupported","reason":"operation intentionally unavailable"}))
    raise SystemExit(0)
samples=[{"iterations":2,"totalMs":2*(i+1),"msPerIteration":i+1} for i in range(request["samples"])]
values=[s["msPerIteration"] for s in samples]
n=len(values)
summary={"medianMs":values[n//2] if n%2 else (values[n//2-1]+values[n//2])/2,"minMs":values[0],"maxMs":values[-1],"meanMs":sum(values)/n,"p95Ms":values[-1]}
if mode == "wrong-statistics":
    summary["medianMs"]=999
if mode == "wrong-case":
    base["caseId"]="someone-elses-case"
if mode == "wrong-samples":
    samples=samples[:-1]
if mode == "noisy":
    print("debug log that violates stdout contract")
fields={name:[1,2] for name in (["flux","fluxError","centroidCol","centroidRow"] if request["case"]["operation"]=="photometry.sap" else ["time","originalTime","flux","fluxError","sourceIndices","period","epoch"])}
if mode == "mismatch":
    fields["flux"][1]=math.nextafter(2, math.inf)
validation={"validationOutput":{"schemaVersion":1,"fields":fields}}
if mode == "missing-validation":
    validation={}
print("diagnostic-only stderr",file=sys.stderr)
print(json.dumps({**base,"status":"ok","setupMs":1,"warmupMs":0,"samples":samples,"summary":summary,"output":{"threads":os.environ.get("OPENBLAS_NUM_THREADS"),"args":sys.argv[2:]},**validation}))
if mode == "nonzero":
    raise SystemExit(3)
'''


class BenchmarkRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="astro-benchmark-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "dataset.json"
        self.dataset.write_text("{}")
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({
            "schemaVersion": 1,
            "datasets": [{"id": "real-data-placeholder", "path": "dataset.json"}],
            "cases": [
                {"id": "sap-basic", "operation": "photometry.sap", "datasetId": "real-data-placeholder", "options": {}},
                {"id": "fold-basic", "operation": "lightcurve.fold", "datasetId": "real-data-placeholder", "options": {}},
            ],
        }))
        self.stub = self.root / "provider.py"
        self.stub.write_text(STUB_PROVIDER)
        self.registry = self.root / "providers.json"
        self.report = self.root / "report.json"

    def providers(self, *modes):
        self.registry.write_text(json.dumps({
            "schemaVersion": 1,
            "providers": [{"id": mode, "command": [sys.executable, str(self.stub), mode]} for mode in modes],
        }))

    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, str(benchmark.HERE / "benchmark.py"), "run", "--manifest", str(self.manifest),
             "--registry", str(self.registry), "--output", str(self.report), "--samples", "3", *arguments],
            cwd=benchmark.ROOT, capture_output=True, text=True, timeout=20,
        )

    def read_report(self):
        return json.loads(self.report.read_text())

    def test_external_provider_and_manifest_need_no_native_scientific_dependencies(self):
        self.providers("good")
        result = self.run_cli("--case", "sap-*", "--threads", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.read_report()
        self.assertEqual(report["counts"], {"ok": 1, "unsupported": 0, "error": 0})
        cell = report["results"][0]
        self.assertEqual(cell["summary"]["medianMs"], 2)
        self.assertEqual(cell["output"]["threads"], "2")
        self.assertGreater(cell["wallMs"], 0)
        self.assertIn("diagnostic-only stderr", cell["stderr"])
        self.assertEqual(report["datasets"][0]["sha256"], benchmark.digest(self.dataset))
        self.assertEqual(report["configuration"]["caseIds"], ["sap-basic"])

    def test_unknown_filters_fail_without_silently_running_everything(self):
        self.providers("good")
        for options in [("--case", "does-not-exist"), ("--provider", "rust-not-registered")]:
            with self.subTest(options=options):
                result = self.run_cli(*options)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.report.exists())

    def test_all_versions_are_compared_and_one_ulp_difference_flags_the_version(self):
        self.providers("good", "same", "mismatch")
        result = self.run_cli("--case", "sap-basic", "--reference-provider", "good")
        self.assertEqual(result.returncode, 1, result.stderr)
        report = self.read_report()
        self.assertEqual(report["counts"]["ok"], 3)
        self.assertEqual(report["validationCounts"]["mismatch"], 1)
        same, different = report["validation"][0]["comparisons"]
        self.assertEqual((same["providerId"], same["status"]), ("same", "exact"))
        self.assertEqual((different["providerId"], different["version"], different["status"]), ("mismatch", "test-1", "mismatch"))
        self.assertEqual(different["differences"][0]["field"], "validationOutput.fields.flux")
        self.assertEqual(different["differences"][0]["firstMismatch"]["index"], 1)
        self.assertIn("mismatch test-1: mismatch", result.stdout)
        self.assertTrue(all("summary" in cell for cell in report["results"]))

    def test_identical_versions_pass_and_lightkurve_is_the_default_reference(self):
        self.providers("good", "lightkurve", "same")
        result = self.run_cli("--case", "sap-basic")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.read_report()
        self.assertEqual(report["configuration"]["referenceProviderId"], "lightkurve")
        self.assertEqual(report["configuration"]["strictExact"], False)
        self.assertEqual(report["validationCounts"]["exact"], 1)
        self.assertEqual([value["providerId"] for value in report["validation"][0]["comparisons"]], ["good", "same"])

    def test_case_tolerance_policy_passes_and_strict_exact_overrides_it(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["cases"][0]["validation"] = {
            "mode": "tolerance",
            "fieldTolerances": {"flux": {"rtol": 1e-12, "atol": 1e-12}},
            "reason": "Allow tiny floating-point drift in flux for stub test.",
        }
        self.manifest.write_text(json.dumps(manifest))
        self.providers("good", "mismatch")
        ok = self.run_cli("--case", "sap-basic", "--reference-provider", "good")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        report = self.read_report()
        self.assertEqual(report["validationCounts"]["within-tolerance"], 1)
        self.assertEqual(report["validation"][0]["status"], "within-tolerance")
        self.assertEqual(report["validation"][0]["comparisons"][0]["toleratedFields"][0]["field"], "validationOutput.fields.flux")
        self.assertIn("within tolerance", ok.stdout)
        strict = self.run_cli("--case", "sap-basic", "--reference-provider", "good", "--strict-exact")
        self.assertEqual(strict.returncode, 1)
        strict_report = self.read_report()
        self.assertEqual(strict_report["configuration"]["strictExact"], True)
        self.assertEqual(strict_report["validationCounts"]["mismatch"], 1)

    def test_invalid_manifest_validation_policy_fails_before_running_providers(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["cases"][0]["validation"] = {"mode": "exact", "fieldTolerances": {"flux": {"rtol": 1e-6}}}
        self.manifest.write_text(json.dumps(manifest))
        self.providers("good")
        result = self.run_cli("--case", "sap-basic")
        self.assertEqual(result.returncode, 1)
        self.assertIn("fieldTolerances", result.stderr)
        self.assertFalse(self.report.exists())

    def test_missing_output_or_failed_reference_never_passes_equality(self):
        for modes, reference in [(('good', 'missing-validation'), 'good'), (('reported-error', 'good'), 'reported-error')]:
            with self.subTest(modes=modes):
                self.providers(*modes)
                result = self.run_cli("--case", "sap-basic", "--reference-provider", reference)
                self.assertEqual(result.returncode, 1)
                report = self.read_report()
                self.assertEqual(report["validationCounts"]["unavailable"], 1)
                self.assertEqual(report["results"][1]["validation"]["status"], "unavailable")

    def test_single_provider_is_explicitly_not_compared_and_bad_reference_fails_early(self):
        self.providers("good")
        result = self.run_cli("--case", "sap-basic")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read_report()["validationCounts"]["not-compared"], 1)
        self.report.unlink()
        result = self.run_cli("--reference-provider", "unselected")
        self.assertEqual(result.returncode, 1)
        self.assertFalse(self.report.exists())

    def test_partial_provider_support_is_explicit_and_other_cells_continue(self):
        self.providers("unsupported", "good", "noisy")
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        report = self.read_report()
        self.assertEqual(report["counts"], {"ok": 2, "unsupported": 2, "error": 2})
        self.assertEqual([(cell["caseId"], cell["provider"]["id"]) for cell in report["results"]], [
            (case, provider) for case in ["sap-basic", "fold-basic"] for provider in ["unsupported", "good", "noisy"]
        ])
        for cell in report["results"]:
            if cell["status"] != "ok":
                self.assertNotIn("summary", cell)

    def test_no_supported_measurements_is_not_a_success(self):
        self.providers("unsupported")
        self.assertNotEqual(self.run_cli().returncode, 0)
        self.assertEqual(self.read_report()["counts"]["unsupported"], 2)

    def test_wrong_statistics_case_ids_or_exit_codes_are_failed_cells(self):
        self.providers("wrong-statistics", "wrong-case", "nonzero", "wrong-samples")
        result = self.run_cli("--case", "sap-basic")
        self.assertNotEqual(result.returncode, 0)
        cells = self.read_report()["results"]
        self.assertEqual(len(cells), 4)
        self.assertTrue(all(cell["status"] == "error" for cell in cells))
        self.assertIn("summary.medianMs", cells[0]["error"])
        self.assertIn("caseId", cells[1]["error"])
        self.assertIn("code 3", cells[2]["error"])
        self.assertIn("expected 3", cells[3]["error"])

    def test_reported_provider_failure_preserves_the_diagnostic_with_nonzero_exit(self):
        self.providers("reported-error")
        result = self.run_cli("--case", "sap-basic")
        self.assertNotEqual(result.returncode, 0)
        cell = self.read_report()["results"][0]
        self.assertEqual(cell["status"], "error")
        self.assertEqual(cell["error"], "real algorithm failure detail")
        self.assertEqual(cell["exitCode"], 2)
        self.assertNotIn("summary", cell)

    def test_dataset_hash_mismatch_fails_before_a_provider_runs(self):
        self.providers("good")
        manifest = json.loads(self.manifest.read_text())
        manifest["datasets"][0]["sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(manifest))
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("hash mismatch", result.stderr)
        self.assertFalse(self.report.exists())

    def test_timeout_and_missing_executable_do_not_stop_the_next_provider(self):
        self.providers("timeout", "good")
        registry = json.loads(self.registry.read_text())
        registry["providers"].insert(1, {"id": "missing", "command": [str(self.root / "missing-command")]})
        self.registry.write_text(json.dumps(registry))
        result = self.run_cli("--case", "sap-basic", "--timeout", "0.2")
        self.assertNotEqual(result.returncode, 0)
        cells = self.read_report()["results"]
        self.assertEqual([cell["status"] for cell in cells], ["error", "error", "ok"])
        self.assertIn("timeout", cells[0]["error"])

    def test_reports_cannot_overwrite_inputs_or_write_to_tracked_source(self):
        self.providers("good")
        result = self.run_cli("--output", str(self.dataset))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.dataset.read_text(), "{}")
        self.assertIn("overwrite", result.stderr)
        original = (benchmark.ROOT / "package.json").read_bytes()
        result = self.run_cli("--output", str(benchmark.ROOT / "package.json"))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((benchmark.ROOT / "package.json").read_bytes(), original)
        self.assertIn("Git-ignored", result.stderr)

    def test_nonignored_new_result_path_is_rejected_before_creation(self):
        with self.assertRaisesRegex(ValueError, "Git-ignored"):
            benchmark.validate_artifact_path(benchmark.ROOT / "scripts/accidental-results.json")
        allowed = benchmark.ROOT / ".cache/astro-benchmark/runs/example.json"
        self.assertEqual(benchmark.validate_artifact_path(allowed), allowed.resolve())

    def test_registry_rejects_duplicates_and_non_argument_commands(self):
        self.providers("good", "good")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            benchmark.load_registry(self.registry)
        self.registry.write_text(json.dumps({"schemaVersion": 1, "providers": [{"id": "unsafe", "command": "echo shell-command"}]}))
        with self.assertRaisesRegex(ValueError, "argument array"):
            benchmark.load_registry(self.registry)

    def test_cli_values_reject_nonfinite_or_invalid_measurement_options(self):
        self.providers("good")
        for options in [("--samples", "0"), ("--warmup", "-1"), ("--min-sample-ms", "nan"), ("--timeout", "inf")]:
            with self.subTest(options=options):
                self.assertNotEqual(self.run_cli(*options).returncode, 0)
                self.assertFalse(self.report.exists())

    def test_provider_arguments_are_passed_without_shell_interpretation(self):
        literal = "literal; $(do-not-run)"
        self.providers("good")
        registry = json.loads(self.registry.read_text())
        registry["providers"][0]["command"].append(literal)
        self.registry.write_text(json.dumps(registry))
        result = self.run_cli("--case", "sap-basic")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read_report()["results"][0]["output"]["args"], [literal])


class TimingTests(unittest.TestCase):
    def test_warmups_and_calibration_are_excluded_from_samples_and_last_output_is_retained(self):
        for warmup in [0, 2]:
            with self.subTest(warmup=warmup):
                calls = []
                result = measure_benchmark(lambda: calls.append(len(calls)) or len(calls), {
                    "warmup": warmup, "samples": 3, "minSampleMs": 0.001, "maxBatchIterations": 1,
                })
                self.assertEqual(result["lastOutput"], max(1, warmup) + 3)
                self.assertEqual(len(result["samples"]), 3)
                self.assertTrue(all(sample["iterations"] == 1 for sample in result["samples"]))
                self.assertGreaterEqual(result["warmupMs"], 0)
                self.assertGreaterEqual(result["calibrationMs"], 0)

    def test_percentile_is_nearest_rank_of_sample_means(self):
        samples = [{"msPerIteration": index} for index in range(1, 21)]
        self.assertEqual(summarize_benchmark(samples), {
            "medianMs": 10.5, "p95Ms": 19, "minMs": 1, "maxMs": 20, "meanMs": 10.5,
        })

    def test_invalid_counts_are_rejected(self):
        base = {"warmup": 1, "samples": 3, "minSampleMs": 25, "maxBatchIterations": 1000}
        for field, value in [("warmup", True), ("samples", 0), ("minSampleMs", float("nan")), ("maxBatchIterations", -1)]:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    measure_benchmark(lambda: None, {**base, field: value})


if __name__ == "__main__":
    unittest.main()
