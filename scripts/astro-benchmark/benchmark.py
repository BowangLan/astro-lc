"""Local, provider-neutral astronomy benchmarks with untimed scientific output checks."""

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

from benchmark_timing import summarize_benchmark, validate_timing_options
from benchmark_validation import normalize_validation_policy, validate_case_outputs


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / ".cache/astro-benchmark"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS", "GOMAXPROCS",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    def invalid_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=invalid_constant)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def validate_artifact_path(path):
    """Keep generated datasets/results outside tracked or nonignored repository paths."""
    path = path.resolve()
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        return path
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", str(relative)],
        cwd=ROOT, capture_output=True, text=True,
    )
    ignored = subprocess.run(
        ["git", "check-ignore", "--quiet", "--", str(relative)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if tracked.returncode == 0 or ignored.returncode != 0:
        raise ValueError(f"Generated data/results must use a Git-ignored cache or a path outside the repository: {path}")
    return path


def load_registry(path):
    value = read_json(path)
    if not isinstance(value, dict) or value.get("schemaVersion") != 1 or not isinstance(value.get("providers"), list):
        raise ValueError("Provider registry requires schemaVersion:1 and providers:[...].")
    providers = []
    seen = set()
    for provider in value["providers"]:
        if not isinstance(provider, dict) or not isinstance(provider.get("id"), str) or not provider["id"]:
            raise ValueError("Every provider requires a nonempty string id.")
        command = provider.get("command")
        if not isinstance(command, list) or not command or any(not isinstance(part, str) or not part for part in command):
            raise ValueError(f"Provider {provider['id']} requires a nonempty command argument array.")
        if provider["id"] in seen:
            raise ValueError(f"Duplicate provider id: {provider['id']}")
        seen.add(provider["id"])
        providers.append(provider)
    if not providers:
        raise ValueError("Provider registry is empty.")
    return providers


def load_manifest(path):
    value = read_json(path)
    if not isinstance(value, dict) or value.get("schemaVersion") != 1:
        raise ValueError("Dataset manifest requires schemaVersion:1.")
    if not isinstance(value.get("datasets"), list) or not isinstance(value.get("cases"), list):
        raise ValueError("Manifest requires datasets:[...] and cases:[...].")
    datasets = {}
    for dataset in value["datasets"]:
        if not isinstance(dataset, dict) or not isinstance(dataset.get("id"), str) or not dataset["id"]:
            raise ValueError("Every dataset requires a nonempty string id.")
        if dataset["id"] in datasets:
            raise ValueError(f"Duplicate dataset id: {dataset['id']}")
        if not isinstance(dataset.get("path"), str) or not dataset["path"]:
            raise ValueError(f"Dataset {dataset['id']} requires a path.")
        dataset_path = Path(dataset["path"])
        if not dataset_path.is_absolute():
            dataset_path = path.parent / dataset_path
        datasets[dataset["id"]] = {**dataset, "path": str(dataset_path.resolve())}
    seen = set()
    for case in value["cases"]:
        if not isinstance(case, dict):
            raise ValueError("Every benchmark case must be an object.")
        for field in ["id", "operation", "datasetId"]:
            if not isinstance(case.get(field), str) or not case[field]:
                raise ValueError(f"Benchmark case requires a nonempty {field}.")
        if case["id"] in seen:
            raise ValueError(f"Duplicate benchmark case id: {case['id']}")
        if case["datasetId"] not in datasets:
            raise ValueError(f"Case {case['id']} references unknown dataset {case['datasetId']}.")
        if not isinstance(case.get("options"), dict):
            raise ValueError(f"Case {case['id']} requires options:{{...}}.")
        if "validation" in case:
            normalize_validation_policy(case["validation"])
        seen.add(case["id"])
    if not value["cases"]:
        raise ValueError("Manifest has no benchmark cases.")
    return value, datasets


def select_cases(cases, patterns):
    if not patterns:
        return cases
    for pattern in patterns:
        if not any(fnmatch.fnmatchcase(case["id"], pattern) for case in cases):
            raise ValueError(f"No benchmark cases match {pattern!r}.")
    return [case for case in cases if any(fnmatch.fnmatchcase(case["id"], pattern) for pattern in patterns)]


def select_providers(providers, requested):
    if not requested:
        return providers
    known = {provider["id"] for provider in providers}
    unknown = set(requested) - known
    if unknown:
        raise ValueError(f"Unknown benchmark providers: {', '.join(sorted(unknown))}.")
    return [provider for provider in providers if provider["id"] in requested]


def require_number(value, field, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{field} must be a finite number >= {minimum}.")


def validate_response(value, provider_id, case_id, sample_count):
    if not isinstance(value, dict) or value.get("schemaVersion") != 1 or value.get("caseId") != case_id:
        raise ValueError("Provider response requires schemaVersion:1 and the requested caseId.")
    provider = value.get("provider")
    if not isinstance(provider, dict) or provider.get("id") != provider_id:
        raise ValueError("Provider response id does not match its registered provider.")
    for field in ["version", "runtime"]:
        if not isinstance(provider.get(field), str) or not provider[field]:
            raise ValueError(f"Provider response requires provider.{field}.")
    status = value.get("status")
    if status not in {"ok", "unsupported", "error"}:
        raise ValueError("Provider status must be ok, unsupported, or error.")
    if status != "ok":
        if value.get("samples") or value.get("summary"):
            raise ValueError("Failed or unsupported cells must not publish timing samples.")
        reason = value.get("error") if status == "error" else value.get("reason")
        if not isinstance(reason, str) or not reason:
            raise ValueError(f"Provider {status} response requires a nonempty reason/error.")
        return value
    for field in ["setupMs", "warmupMs"]:
        require_number(value.get(field), field)
    if "calibrationMs" in value:
        require_number(value["calibrationMs"], "calibrationMs")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != sample_count:
        raise ValueError(f"Provider returned {len(samples) if isinstance(samples, list) else 'invalid'} samples; expected {sample_count}.")
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Timing samples must be objects.")
        iterations = sample.get("iterations")
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("Sample iterations must be a positive integer.")
        require_number(sample.get("totalMs"), "samples[].totalMs")
        require_number(sample.get("msPerIteration"), "samples[].msPerIteration")
        if not math.isclose(sample["msPerIteration"], sample["totalMs"] / iterations, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError("Sample msPerIteration does not equal totalMs/iterations.")
    expected = summarize_benchmark(samples)
    summary = value.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("Successful cells require a timing summary.")
    for field, calculated in expected.items():
        require_number(summary.get(field), f"summary.{field}")
        if not math.isclose(summary[field], calculated, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError(f"summary.{field} does not match measured samples.")
    return value


def failed_cell(provider, case, error, wall_ms, stderr=""):
    return {
        "schemaVersion": 1,
        "provider": {"id": provider["id"], "version": "unknown", "runtime": "unknown"},
        "caseId": case["id"], "status": "error", "error": error,
        "wallMs": wall_ms, "command": provider["command"], "stderr": stderr,
    }


def provider_process(command, request, timeout, environment):
    """A timeout must stop the provider runtime, including uv/compiler child processes."""
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", cwd=ROOT, env=environment,
        start_new_session=os.name == "posix",
    )
    try:
        stdout, stderr = process.communicate(json.dumps(request, allow_nan=False), timeout=timeout)
    except BaseException as error:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        if isinstance(error, subprocess.TimeoutExpired):
            raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from error
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def run_provider(provider, case, dataset_path, timing, timeout, environment):
    request = {"schemaVersion": 1, "case": case, "datasetPath": str(dataset_path), **timing}
    started = time.perf_counter_ns()
    try:
        process = provider_process(provider["command"], request, timeout, environment)
    except subprocess.TimeoutExpired as error:
        stderr = error.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return failed_cell(provider, case, f"Provider exceeded {timeout:g}s timeout.", (time.perf_counter_ns() - started) / 1_000_000, stderr)
    except (OSError, ValueError) as error:
        return failed_cell(provider, case, str(error), (time.perf_counter_ns() - started) / 1_000_000)
    wall_ms = (time.perf_counter_ns() - started) / 1_000_000
    try:
        value = json.loads(process.stdout, parse_constant=lambda number: (_ for _ in ()).throw(ValueError(f"Non-finite JSON number: {number}")))
        validate_response(value, provider["id"], case["id"], timing["samples"])
        if process.returncode != 0 and value["status"] != "error":
            raise ValueError(f"Provider exited with code {process.returncode}.")
    except (ValueError, TypeError) as error:
        detail = str(error)
        if not process.stdout.strip():
            detail = f"Provider returned no JSON (exit {process.returncode})."
        return failed_cell(provider, case, f"Invalid provider result: {detail}", wall_ms, process.stderr)
    return {**value, "wallMs": wall_ms, "command": provider["command"], "stderr": process.stderr, "exitCode": process.returncode}


def prepare(cache, download, threads):
    validate_artifact_path(cache / "manifest.json")
    command = ["uv", "run", "--locked", "--extra", "benchmark", "--project", "apps/api", "python", str(HERE / "prepare_data.py"), "--cache", str(cache)]
    if download:
        command.append("--download")
    environment = {**os.environ, **{key: str(threads) for key in THREAD_VARIABLES}}
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def git_metadata():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def run(args):
    cache = args.cache.resolve()
    providers = select_providers(load_registry(args.registry), args.provider)
    provider_ids = [provider["id"] for provider in providers]
    reference_id = args.reference_provider or ("lightkurve" if "lightkurve" in provider_ids else provider_ids[0])
    if reference_id not in provider_ids:
        raise ValueError("--reference-provider must name a selected provider.")
    timing = {"warmup": args.warmup, "samples": args.samples, "minSampleMs": args.min_sample_ms, "maxBatchIterations": args.max_batch_iterations}
    validate_timing_options(timing)
    require_number(args.timeout, "timeout", 0.001)
    if args.output:
        validate_artifact_path(args.output)
    manifest_path = (args.manifest or cache / "manifest.json").resolve()
    if args.download or not manifest_path.exists():
        if args.manifest and not manifest_path.exists():
            raise ValueError(f"Custom manifest does not exist: {manifest_path}")
        prepare(cache, args.download, args.threads)
    manifest, datasets = load_manifest(manifest_path)
    cases = select_cases(manifest["cases"], args.case)
    dataset_receipts = []
    selected_dataset_ids = dict.fromkeys(case["datasetId"] for case in cases)
    for key in selected_dataset_ids:
        dataset = datasets[key]
        path = Path(dataset["path"])
        if not path.is_file():
            raise ValueError(f"Prepared dataset missing: {path}; rerun prepare.")
        actual = digest(path)
        if "sha256" in dataset and dataset["sha256"] != actual:
            raise ValueError(f"Prepared dataset hash mismatch: {path}; rerun prepare.")
        dataset_receipts.append({**dataset, "sha256": actual})
    filename = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + f"-{os.getpid()}.json"
    output = validate_artifact_path(args.output or cache / "runs" / filename)
    if output.suffix.lower() != ".json":
        raise ValueError("Benchmark reports must use a .json path.")
    reserved = {manifest_path, args.registry.resolve(), *(Path(dataset["path"]) for dataset in datasets.values())}
    if output in reserved:
        raise ValueError("Report output must not overwrite a manifest, registry, or prepared dataset.")
    thread_environment = {key: str(args.threads) for key in THREAD_VARIABLES}
    environment = {**os.environ, **thread_environment}
    validation_policy_text = (
        "Fresh seeded untimed execution; strict zero-tolerance exact numeric equality on all cases "
        "(--strict-exact), including signed zero; matching NaNs compare equal. Storage dtypes and "
        "implementation diagnostics excluded. Periodogram columns ordered by ascending period. "
        "Every selected version compared to the reference; missing/failed outputs never pass."
        if args.strict_exact else
        "Fresh seeded untimed execution; deterministic cases use zero-tolerance exact numeric equality "
        "(including signed zero, matching NaNs equal), while solver/FFT/spline-backed cases declare "
        "explicit per-field tolerances and allowlisted optional fields in validation[].policy. "
        "Storage dtypes and implementation diagnostics excluded. Periodogram columns ordered by "
        "ascending period. Every selected version compared to the reference; missing/failed outputs never pass."
    )
    report = {
        "schemaVersion": 1, "startedAt": utc_now(),
        "manifest": {"path": str(manifest_path), "sha256": digest(manifest_path)},
        "configuration": {**timing, "timeoutSeconds": args.timeout, "threads": args.threads,
                          "threadEnvironment": thread_environment, "caseIds": [case["id"] for case in cases],
                          "providerIds": provider_ids, "referenceProviderId": reference_id,
                          "strictExact": args.strict_exact},
        "environment": {"os": platform.platform(), "architecture": platform.machine(),
                        "cpuCount": os.cpu_count(), "orchestratorPython": platform.python_version(), "git": git_metadata()},
        "providers": providers, "cases": cases,
        "harness": {"runnerSha256": digest(HERE / "benchmark.py"),
                    "casesSha256": digest(HERE / "benchmark_cases.py"),
                    "timingSha256": digest(HERE / "benchmark_timing.py"),
                    "validationSha256": digest(HERE / "benchmark_validation.py"),
                    "registry": {"path": str(args.registry.resolve()), "sha256": digest(args.registry)}},
        "datasets": dataset_receipts,
        "timingBoundary": "Prepared callable only; imports, input preparation, JSON/IPC, process startup, output summaries, and output validation excluded. wallMs records full provider subprocess duration. Natural allocation and GC costs remain in timed calls.",
        "validationPolicy": validation_policy_text,
        "validation": [],
        "results": [],
    }
    for case in cases:
        case_results = []
        for provider in providers:
            print(f"{case['id']} / {provider['id']} ...", flush=True)
            result = run_provider(provider, case, Path(datasets[case["datasetId"]]["path"]), timing, args.timeout, environment)
            report["results"].append(result)
            case_results.append(result)
            if result["status"] == "ok":
                print(f"  median {result['summary']['medianMs']:.6g} ms/call; p95 sample mean {result['summary']['p95Ms']:.6g} ms", flush=True)
            else:
                print(f"  {result['status']}: {result.get('error', result.get('reason', ''))}", flush=True)
        validation = validate_case_outputs(case, case_results, reference_id, strict_exact=args.strict_exact)
        report["validation"].append(validation)
        print(f"  validation: {validation['status']} (reference {reference_id} {validation['referenceVersion']})", flush=True)
        for comparison in validation["comparisons"]:
            print(f"    {comparison['providerId']} {comparison['version']}: {comparison['status']}", flush=True)
            for difference in comparison.get("differences", []):
                first = difference.get("firstMismatch")
                if first:
                    tol = difference.get("tolerance")
                    parts = []
                    if difference.get("kind") == "length":
                        parts.append(f"length {difference['actualLength']} != {difference['referenceLength']}")
                    if difference.get("nonfiniteMismatch"):
                        parts.append("nonfinite mismatch")
                    if tol and "maxAbsDiff" in difference:
                        parts.append(
                            f"exceeds atol={tol['atol']:g}, rtol={tol['rtol']:g}; "
                            f"max abs={difference['maxAbsDiff']:.3e}, max rel={difference['maxRelDiff']:.3e}"
                        )
                    tol_note = f" ({'; '.join(parts)})" if parts else ""
                    detail = f"[{first['index']}]: reference={first['referenceValue']!r}, actual={first['actualValue']!r}; {difference['mismatchCount']} different{tol_note}"
                else:
                    detail = f" missing from {difference['missingFrom']}"
                print(f"      {difference['field']}{detail}", flush=True)
            for item in comparison.get("toleratedFields", []):
                tol = item["tolerance"]
                print(
                    f"      {item['field']}: within tolerance ({item['differingCount']}/{item['length']} differ; "
                    f"max abs={item['maxAbsDiff']:.3e}, max rel={item['maxRelDiff']:.3e} <= atol={tol['atol']:g}, rtol={tol['rtol']:g})",
                    flush=True,
                )
            for item in comparison.get("skippedOptionalFields", []):
                print(f"      {item['field']}: allowlisted optional field omitted by {item['missingFrom']}", flush=True)
            if comparison.get("reason"):
                print(f"      {comparison['reason']}", flush=True)
        if validation.get("reason"):
            print(f"    {validation['reason']}", flush=True)
    report["completedAt"] = utc_now()
    report["counts"] = {status: sum(result["status"] == status for result in report["results"]) for status in ["ok", "unsupported", "error"]}
    report["validationCounts"] = {status: sum(value["status"] == status for value in report["validation"])
                                  for status in ["exact", "within-tolerance", "mismatch", "unavailable", "not-compared"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"Report: {output}", flush=True)
    return 1 if (report["counts"]["error"] or not report["counts"]["ok"]
                 or report["validationCounts"]["mismatch"] or report["validationCounts"]["unavailable"]) else 0


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    commands = value.add_subparsers(dest="command", required=True)
    for name in ["prepare", "run", "list"]:
        command = commands.add_parser(name)
        command.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
        command.add_argument("--manifest", type=Path)
        command.add_argument("--registry", type=Path, default=HERE / "providers.json")
        if name in {"prepare", "run"}:
            command.add_argument("--download", action="store_true", help="allow missing real data/calibration downloads; cached files are reused")
            command.add_argument("--threads", type=positive_int, default=1)
        if name == "run":
            command.add_argument("--case", action="append", help="case ID or shell-style glob; repeat to select several")
            command.add_argument("--provider", action="append", help="registered provider ID; repeat to select several")
            command.add_argument("--reference-provider", help="equality reference among selected providers; defaults to lightkurve, otherwise the first selected provider")
            command.add_argument("--strict-exact", action="store_true", help="override per-case tolerances and require zero-tolerance exact equality on all cases")
            command.add_argument("--warmup", type=nonnegative_int, default=1)
            command.add_argument("--samples", type=positive_int, default=5)
            command.add_argument("--min-sample-ms", type=float, default=25)
            command.add_argument("--max-batch-iterations", type=positive_int, default=1000)
            command.add_argument("--timeout", type=float, default=180, help="maximum seconds per provider/case process, including setup")
            command.add_argument("--output", type=Path, help="JSON report in an ignored directory or outside the repository")
        if name == "list":
            command.add_argument("--json", action="store_true")
            command.add_argument("--providers", action="store_true", help="list provider commands without loading a data manifest")
    return value


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if not arguments or (arguments[0].startswith("-") and arguments[0] not in {"--help", "-h"}):
        arguments = ["run", *arguments]
    args = parser().parse_args(arguments)
    try:
        if args.command == "prepare":
            if args.manifest:
                raise ValueError("prepare writes --cache/manifest.json; --manifest is only for run/list.")
            prepare(args.cache.resolve(), args.download, args.threads)
            return 0
        if args.command == "list":
            if args.providers:
                providers = load_registry(args.registry)
                if args.json:
                    print(json.dumps(providers, indent=2))
                else:
                    for provider in providers:
                        print(f"{provider['id']}: {' '.join(provider['command'])}")
                return 0
            manifest_path = (args.manifest or args.cache / "manifest.json").resolve()
            if not manifest_path.exists():
                raise ValueError(f"No prepared manifest at {manifest_path}; run prepare first (add --download for missing data).")
            manifest, _ = load_manifest(manifest_path)
            if args.json:
                print(json.dumps(manifest["cases"], indent=2))
            else:
                for case in manifest["cases"]:
                    print(f"{case['id']}: {case['operation']} on {case['datasetId']}")
            return 0
        return run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Benchmark error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Benchmark interrupted; active provider stopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
