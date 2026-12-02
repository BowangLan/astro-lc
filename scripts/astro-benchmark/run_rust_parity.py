"""Build and run independent oracle suites for the existing Rust algorithms."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OPERATIONS = (
    "bin",
    "flatten",
    "fold",
    "outliers",
    "pld",
    "sff",
    "cbv",
    "bls",
    "lomb-scargle",
    "transit",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", action="append", choices=OPERATIONS)
    parser.add_argument(
        "--download", action="store_true", help="Allow pinned missing sample downloads"
    )
    parser.add_argument(
        "--native-accelerate",
        action="store_true",
        help="Explicit macOS reference numerical backend",
    )
    parser.add_argument(
        "--report-dir", type=Path, default=ROOT / ".cache/astro-benchmark/rust-parity"
    )
    args = parser.parse_args()
    operations = list(dict.fromkeys(args.operation or OPERATIONS))
    env = dict(os.environ)
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        env[name] = "1"
    args.report_dir = args.report_dir.resolve()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.report_dir / "summary.json"
    summary_path.unlink(missing_ok=True)
    suites = {}
    for operation in operations:
        directory = HERE / f"{operation}-parity"
        candidates = sorted(directory.glob("test_*lightkurve_parity.py"))
        if not candidates:
            raise RuntimeError(
                f"Expected an independent {operation} oracle suite in {directory}"
            )
        suites[operation] = candidates
    # The shared binding covers bin and helper tests. Build it first so its
    # build script cannot replace the final explicitly selected provider backend.
    if any(
        operation in operations for operation in ("bin", "fold", "outliers", "transit")
    ):
        subprocess.run(
            [
                sys.executable,
                str(HERE / "build_native.py"),
                "--operation",
                "bin",
                "--python-only",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
    if any(operation in operations for operation in ("flatten", "transit")):
        trace_target = ROOT / ".cache/flatten-parity-trace-target"
        trace_build = [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            str(HERE / "flatten-parity/trace-provider/Cargo.toml"),
            "--target-dir",
            str(trace_target),
        ]
        if args.native_accelerate:
            trace_build += ["--features", "native-accelerate"]
        subprocess.run(trace_build, cwd=ROOT, env=env, check=True)
        env["ASTRO_FLATTEN_TRACE_BINARY"] = str(
            trace_target / "release/astro-flatten-parity-trace"
        )
    build = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "--manifest-path",
        str(HERE / "rust-provider/Cargo.toml"),
        "--target-dir",
        str(ROOT / "target"),
    ]
    if args.native_accelerate:
        build += ["--features", "native-accelerate"]
    subprocess.run(build, cwd=ROOT, env=env, check=True)
    for name in (
        "ASTRO_FLATTEN_BINARY",
        "ASTRO_BLS_BINARY",
        "ASTRO_LS_BINARY",
        "ASTRO_SFF_BINARY",
        "ASTRO_TRANSIT_BINARY",
    ):
        env[name] = str(ROOT / "target/release/astro-benchmark-rust")
    started = datetime.now(timezone.utc).isoformat()
    results = []
    for operation in operations:
        destination = args.report_dir / operation
        destination.mkdir(parents=True, exist_ok=True)
        for suite in suites[operation]:
            report = destination / (suite.stem + ".json")
            # A failing run must not leave an old success report here.
            report.unlink(missing_ok=True)
            command = [sys.executable, str(suite), "--report", str(report)]
            if operation in {"pld", "flatten", "bls"}:
                command += [
                    "--backend",
                    "native-accelerate" if args.native_accelerate else "portable",
                ]
            if args.download:
                command.append("--download")
            print(f"Running {operation}: {suite.name}", flush=True)
            result = subprocess.run(command, cwd=ROOT, env=env, check=False)
            evidence = json.loads(report.read_text()) if report.exists() else {}
            explicit_gate = evidence.get("parityComplete", evidence.get("passed"))
            results.append(
                {
                    "operation": operation,
                    "suite": suite.name,
                    "exitCode": result.returncode,
                    "parityComplete": explicit_gate,
                    "report": str(report) if report.exists() else None,
                }
            )
    summary = {
        "schemaVersion": 1,
        "startedAt": started,
        "completedAt": datetime.now(timezone.utc).isoformat(),
        "backend": "native-accelerate" if args.native_accelerate else "portable",
        "operations": operations,
        "results": results,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return (
        0
        if all(
            result["exitCode"] == 0
            and result["report"] is not None
            and result["parityComplete"] is not False
            for result in results
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
