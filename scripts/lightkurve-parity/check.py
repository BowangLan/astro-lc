"""Run cached input preparation, matrix enumeration, oracle, and exact comparison."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["smoke", "workflows", "pi-mensae"], default="workflows")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--import", dest="imports", action="append", default=[])
    parser.add_argument("--cadences", type=int, default=512)
    parser.add_argument("--selection", choices=["finite", "raw"], default="finite")
    parser.add_argument("--domains", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--target", choices=["worker", "algorithm", "frontend-inputs"], default="worker")
    parser.add_argument("--strict-exact", action="store_true", help="Pi Mensae suite: override explicit float/detrending tolerances.")
    args = parser.parse_args()
    if args.suite == "pi-mensae":
        if args.target != "worker" or args.domains or args.imports or args.cadences != 512 or args.selection != "finite":
            parser.error("Pi Mensae uses full checked-in source data and actual Studio workers; target/domain/import/cadence overrides are unsupported.")
        command = [sys.executable, str(Path(__file__).with_name("pi-mensae-parity.py")), "--cache", str(args.cache.resolve())]
        if args.report:
            command += ["--report", str(args.report.resolve())]
        if args.strict_exact:
            command += ["--strict-exact"]
        return subprocess.run(command, cwd=ROOT, env={**os.environ, "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}, check=False).returncode
    if args.strict_exact:
        parser.error("--strict-exact is available for --suite pi-mensae only.")
    common = ["--cache", str(args.cache.resolve())]
    prepare = [sys.executable, str(Path(__file__).with_name("prepare.py")), *common,
               "--cadences", str(args.cadences), "--selection", args.selection]
    if args.download:
        prepare += ["--download"]
    for item in args.imports:
        prepare += ["--import", item]
    matrix = ["bun", "scripts/lightkurve-parity/run.ts"]
    suite = ["--suite", args.suite]
    commands = [prepare, [*matrix, "plan", *common, *suite],
                [sys.executable, str(Path(__file__).with_name("reference.py")), *common, *suite],
                [*matrix, "compare", *common, *suite, "--target", args.target]]
    if args.domains:
        commands[1] += ["--domains", str(args.domains.resolve())]
    if args.report:
        commands[-1] += ["--report", str(args.report.resolve())]
    if args.target == "algorithm":
        commands.insert(-1, [sys.executable, str(Path(__file__).with_name("library-inputs.py")), *common, *suite])
    env = {**os.environ, "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, env=env, check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
