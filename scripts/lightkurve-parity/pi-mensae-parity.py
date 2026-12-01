"""Fresh native Lightkurve oracle versus actual Studio workers for the Pi Mensae tutorial."""

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "scripts/astro-benchmark"
sys.path.insert(0, str(BENCHMARK))
from benchmark import validate_artifact_path
from benchmark_cases import BENCHMARK_CASES
from benchmark_validation import validate_case_outputs
from pi_mensae_dataset import prepare_pi_mensae_dataset
from transit_reference import run_native_transit, native_transit_columns


def run_suite(cache: Path, report: Path, strict_exact=False):
    import astropy
    import lightkurve as lk
    import numpy as np

    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    cache = cache.resolve() / "pi-mensae"
    report = report.resolve()
    validate_artifact_path(report)
    validate_artifact_path(cache / "native.json")
    cache.mkdir(parents=True, exist_ok=True)
    data, lc = prepare_pi_mensae_dataset()
    spec = next(case for case in BENCHMARK_CASES if case["id"] == "transit-pi-mensae-tutorial")
    case = {key: value for key, value in spec.items() if key in {"id", "operation", "datasetId", "options", "validation"}}
    native = run_native_transit(lc, case["options"])
    # The native oracle is regenerated every run; never compare against committed expected flux.
    fields = native_transit_columns(native)
    def encode(values):
        from math import copysign, isnan, isinf
        values = np.asarray(values.value if hasattr(values, "value") else values).reshape(-1)
        return ["NaN" if isnan(float(v)) else ("+Infinity" if v > 0 else "-Infinity") if isinf(float(v))
                else "-0" if v == 0 and copysign(1, float(v)) < 0 else float(v) for v in values]
    reference = {
        "schemaVersion": 1, "caseId": case["id"], "status": "ok",
        "provider": {"id": "lightkurve", "version": lk.__version__, "runtime": platform.python_version(),
                     "numpy": np.__version__, "astropy": astropy.__version__},
        "validationOutput": {"schemaVersion": 1, "fields": {key: encode(values) for key, values in fields.items()}},
    }
    native_path = cache / "native.json"
    native_path.write_text(json.dumps(reference, allow_nan=False) + "\n")
    actual_path = cache / "studio-worker.json"
    subprocess.run(["bun", str(Path(__file__).with_name("pi-mensae-replay.ts")), data["sourceFitsPath"], str(actual_path)], cwd=ROOT, check=True, timeout=120)
    actual = json.loads(actual_path.read_text())
    summary = validate_case_outputs(case, [reference, actual], "lightkurve", strict_exact=strict_exact)
    artifacts = [{"providerId": provider, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                 for provider, path in [("lightkurve", native_path), ("studio-worker", actual_path)]]
    result = {"schemaVersion": 1, "suite": "pi-mensae", "target": "studio-workers", "case": case,
              "startedAt": started_at, "completedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
              "strictExact": strict_exact, "dataset": {"id": data["id"], "provenance": data["provenance"]},
              "validation": summary, "artifacts": artifacts,
              "providers": [reference["provider"], actual["provider"]],
              "referenceGenerator": {"path": str(Path(__file__).resolve()), "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                     "dependencies": {name: hashlib.sha256((BENCHMARK / name).read_bytes()).hexdigest() for name in ("pi_mensae_dataset.py", "transit_reference.py", "benchmark_cases.py", "benchmark_validation.py")}}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Pi Mensae worker parity: {summary['status']} — {report}")
    for comparison in summary["comparisons"]:
        for difference in comparison.get("differences", []):
            print(json.dumps(difference), file=sys.stderr)
    return 0 if summary["status"] in {"exact", "within-tolerance"} else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--strict-exact", action="store_true")
    args = parser.parse_args()
    return run_suite(args.cache, args.report or args.cache / "pi-mensae/report.json", args.strict_exact)


if __name__ == "__main__":
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.exit(main())
