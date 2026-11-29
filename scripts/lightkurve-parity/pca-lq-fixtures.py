"""Repackage the fourteen durable LQ fixtures from saved native SVD controls.

This standalone standard-library tool does not evaluate native or production
numerics, search targets, download data, or modify its input caches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INDEPENDENT_IDS = (
    "3-7-positive-0",
    "5-12-cancellation-0",
    "5-29-normal-0",
    "18-37-normal-0",
    "18-60-binary-scaled-0",
    "25-50-normal-0",
)
MEANING = (
    "Native DGELQF and DORGLQ economic factorization targets; algorithm controls "
    "use cached actual inputs and independent matrices."
)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as error:
        raise ValueError(f"Missing saved native input: {path}") from error


def fixture(case_id: str, native: dict[str, Any]) -> dict[str, Any]:
    reduction = native.get("reduction")
    if native.get("route") != "lq" or not isinstance(reduction, dict):
        raise ValueError(f"Saved native case is not an LQ reduction: {case_id}")
    return {
        "id": case_id,
        "input": native["input"],
        "packed": reduction["packed"],
        "tau": reduction["tau"],
        "orthogonal": reduction["orthogonal"],
    }


def build(cache: Path) -> dict[str, Any]:
    directory = cache / "pca-general-svd"
    independent = read_json(directory / "independent.json")
    by_id = {case["id"]: case for case in independent["cases"]}
    if len(by_id) != len(independent["cases"]):
        raise ValueError("Independent native case identifiers are duplicated")
    cases = []
    for case_id in INDEPENDENT_IDS:
        if case_id not in by_id:
            raise ValueError(f"Missing independent native LQ case: {case_id}")
        cases.append(fixture(case_id, by_id[case_id]))

    manifest = read_json(directory / "manifest.json")
    actual = [entry for entry in manifest if entry["route"] == "lq"]
    if len(actual) != 8:
        raise ValueError(f"Expected eight saved actual LQ reductions, found {len(actual)}")
    for entry in actual:
        filename = Path(entry["path"]).name
        if filename != entry["id"] + ".json":
            raise ValueError(f"Native manifest path does not match its identifier: {entry}")
        native = read_json(directory / filename)
        if native["metadata"]["inputSha256"] != entry["id"]:
            raise ValueError(f"Native input identity does not match its manifest: {entry['id']}")
        cases.append(fixture(entry["id"], native))
    if len({case["id"] for case in cases}) != 14:
        raise ValueError("The fourteen durable LQ case identifiers must be distinct")
    return {"meaning": MEANING, "cases": cases}


def require_equal(actual: Any, expected: Any, path: str = "fixture") -> None:
    """Exact JSON structure and numerical equality, without decimal rounding."""
    if isinstance(actual, dict):
        if not isinstance(expected, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Object fields differ at {path}")
        for field, value in actual.items():
            require_equal(value, expected[field], f"{path}.{field}")
    elif isinstance(actual, list):
        if not isinstance(expected, list) or len(actual) != len(expected):
            raise ValueError(f"Array lengths differ at {path}")
        for index, (value, target) in enumerate(zip(actual, expected)):
            require_equal(value, target, f"{path}[{index}]")
    elif actual != expected:
        raise ValueError(f"Values differ at {path}: {actual!r} != {expected!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/lightkurve-parity")
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination fixture JSON; use an ignored temporary path for verification.")
    parser.add_argument("--check-against", type=Path,
                        help="Require exact numerical/structural equality with this saved fixture.")
    args = parser.parse_args()
    try:
        result = build(args.cache)
        if args.check_against:
            require_equal(result, read_json(args.check_against))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Reused native arrays for {len(result['cases'])} LQ fixtures: {args.output}")
    if args.check_against:
        print(f"Exact numerical and structural match: {args.check_against}")


if __name__ == "__main__":
    main()
