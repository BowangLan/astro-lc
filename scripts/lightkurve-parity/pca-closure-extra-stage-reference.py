"""Verify and cache a later PCA stage when earlier portable PCA stages match.

Uses an existing full native trace and verifies its input/center hashes against
the original all-stage audit before replaying every native kernel boundary.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import fbpca
import numpy as np

from reference import ROOT, environment, write_json

spec = importlib.util.spec_from_file_location("pca_native", Path(__file__).with_name("pca-closure-native.py"))
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def describe(value):
    array = np.asarray(value)
    return {"shape": array.shape, "sha256": hashlib.sha256(np.asarray(array, dtype="<f8", order="C").tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--stage", type=int, required=True)
    args = parser.parse_args()
    cache = ROOT / ".cache/lightkurve-parity"
    path = cache / "pca-closure-internal" / (args.case + ".json")
    archive = json.loads(path.read_text())
    original = json.loads((cache / "pld-prestage-audit" / (args.case + ".json")).read_text())
    stage = archive["stages"][args.stage]
    index = json.loads((cache / "workflows/reference-index.json").read_text())
    native_environment = environment()
    if native_environment != index["environment"]:
        raise ValueError("Native runtime differs from the original reference")

    def values(ref):
        matrix = archive["matrices"][ref["sha256"]]
        return np.asarray(matrix["values"], dtype=matrix["dtype"])

    array = np.array(values(stage["input"]), order=stage["input"]["layout"])
    center = (array.sum(axis=0) / len(array)).reshape(1, -1)
    if helper.numeric_hash(array.T) != original["stages"][args.stage]["input"]["sha256"]:
        raise ValueError("Native stage input differs from the all-stage audit")
    if helper.numeric_hash(center) != original["stages"][args.stage]["center"]["sha256"]:
        raise ValueError("Native stage center differs from the all-stage audit")
    seed = original["config"].get("randomSeed")
    np.random.seed(42 if seed is None else seed)
    for previous in archive["stages"][:args.stage]:
        uniforms = [op for op in previous["operations"] if op["kind"] == "uniform"]
        for op in uniforms:
            expected = values(op["result"])
            actual = np.random.uniform(-1, 1, size=expected.shape)
            if not np.array_equal(actual, expected):
                raise ValueError("Earlier native random-state consumption changed")
    originals = {name: getattr(fbpca, name) for name in ["lu", "qr", "svd"]}
    original_uniform = np.random.uniform
    operations, uniforms = [], []

    def wrap(kind):
        def operation(input_array, *positional, **keywords):
            result = originals[kind](input_array, *positional, **keywords)
            operations.append({"kind": kind, "input": describe(input_array), "results": [describe(x) for x in result]})
            return result
        return operation

    def uniform(*positional, **keywords):
        result = original_uniform(*positional, **keywords)
        uniforms.append(result)
        return result

    for name in originals:
        setattr(fbpca, name, wrap(name))
    np.random.uniform = uniform
    try:
        result = fbpca.pca(array, stage["k"], n_iter=stage["n_iter"])
    finally:
        for name, function in originals.items():
            setattr(fbpca, name, function)
        np.random.uniform = original_uniform
    expected_operations = [op for op in stage["operations"] if op["kind"] in originals]
    if len(operations) != len(expected_operations):
        raise ValueError("Native kernel operation count changed")
    expected_uniforms = [values(op["result"]) for op in stage["operations"] if op["kind"] == "uniform"]
    if len(uniforms) != len(expected_uniforms) or any(not np.array_equal(a, e) for a, e in zip(uniforms, expected_uniforms)):
        raise ValueError("Native later-stage random matrix changed")
    for actual, expected in zip(operations, expected_operations):
        if actual["input"]["sha256"] != describe(values(expected["input"]))["sha256"]:
            raise ValueError("Native later-stage kernel input changed")
        if any(a["sha256"] != describe(values(e))["sha256"] for a, e in zip(actual["results"], expected["result"])):
            raise ValueError("Native later-stage kernel output changed")
    output = cache / "pca-first-stage" / f"{args.case}.stage-{args.stage}.json"
    write_json(output, {"metadata": {"id": args.case, "stageIndex": args.stage,
               "generatorSha256": helper.file_hash(__file__), "archiveSha256": helper.file_hash(path),
               "sourceSha256": archive["metadata"]["sourceSha256"], "rawInputSha256": archive["metadata"]["rawInputSha256"],
               "matrixSha256": index["matrixSha256"], "nativeEnvironment": native_environment},
               "stage": {"name": stage["name"], "input": array, "center": center,
                         "k": stage["k"], "n_iter": stage["n_iter"], "operations": operations,
                         "uniform": uniforms[0] if uniforms else None}})
    print(f"Verified later-stage native kernel replay: {args.case}, stage {args.stage}, {len(operations)} operations -> {output}")


if __name__ == "__main__":
    main()
