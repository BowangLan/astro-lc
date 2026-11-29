"""Capture exact native matrix-vector products and their storage metadata."""

import argparse
import importlib.util
import json
import warnings
from pathlib import Path

from reference import ROOT, write_json

spec = importlib.util.spec_from_file_location("pca_closure_native", Path(__file__).with_name("pca-closure-native.py"))
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--case")
    args = parser.parse_args()
    plan = json.loads((args.cache / "workflows/plan.json").read_text())
    cases = {c["id"]: c for c in plan["cases"]}
    sources = {s["id"]: s for s in plan["sources"]}
    directory = args.cache / "pca-closure"
    paths = json.loads((directory / "actual-manifest.json").read_text())
    output = []
    for i, path in enumerate(paths):
        actual = json.loads(Path(path).read_text())
        if args.case and args.case != actual["id"]:
            continue
        case = cases[actual["id"]]
        js = next(run for run in actual["runs"] if run["mode"] == "actual")
        run = native.run_native(sources[case["dataset"]], actual["config"], js["stages"], js["coefficients"], dot_inputs=True)
        for item in run["dotInputs"]:
            item.update(id=actual["id"], source=case["dataset"], sparse=actual["config"]["sparse"])
            destination = directory / f"{actual['id']}-{item['name']}.dot.json"
            write_json(destination, item)
            output.append(str(destination.resolve()))
        if (i + 1) % 25 == 0:
            print(f"PLD dot inputs {i + 1}/{len(paths)}", flush=True)
    write_json(directory / "dot-manifest.json", output)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
