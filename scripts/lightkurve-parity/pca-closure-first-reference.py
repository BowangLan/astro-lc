"""Capture every native first-PCA kernel boundary for all470 PLD cases.

Keep complete initial input/center/random values, then only row-major binary64
hashes of intermediate arrays. Reuse captures when the input, generator, and
native environment are unchanged. No astronomy searches or downloads occur.
"""
import hashlib
import importlib.util
import json
import warnings
from pathlib import Path

import fbpca
import numpy as np

from reference import ROOT, environment, write_json

spec = importlib.util.spec_from_file_location(
    "pca_closure_native", Path(__file__).with_name("pca-closure-native.py")
)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def describe(value):
    array = np.asarray(value)
    binary64 = np.asarray(array, dtype="<f8", order="C")
    return {"shape": array.shape, "dtype": array.dtype.str,
            "sha256": hashlib.sha256(binary64.tobytes()).hexdigest()}


def main():
    cache = ROOT / ".cache/lightkurve-parity"
    directory = cache / "pca-first-stage"
    directory.mkdir(exist_ok=True)
    plan = json.loads((cache / "workflows/plan.json").read_text())
    index = json.loads((cache / "workflows/reference-index.json").read_text())
    cases = {case["id"]: case for case in plan["cases"]}
    sources = {source["id"]: source for source in plan["sources"]}
    paths = json.loads((cache / "pld-prestage-audit/manifest.json").read_text())
    native_environment = environment()
    if native_environment != index["environment"]:
        raise ValueError("Native runtime changed since the exact oracle capture")
    generator_sha = native.file_hash(__file__)
    outputs = []
    for path in paths:
        fixture = json.loads(Path(path).read_text())
        case_id = fixture["id"]
        source = sources[cases[case_id]["dataset"]]
        metadata = {
            "cacheVersion": 2, "id": case_id, "sourceSha256": source["sha256"],
            "rawInputSha256": native.file_hash(source["path"]),
            "fixtureSha256": native.file_hash(path), "generatorSha256": generator_sha,
            "fbpcaSha256": native.file_hash(fbpca.__file__),
            "matrixSha256": plan["matrixSha256"], "nativeEnvironment": native_environment,
        }
        output = directory / f"{case_id}.json"
        if output.exists() and json.loads(output.read_text()).get("metadata") == metadata:
            outputs.append(str(output))
            continue
        first, stage_index = None, 0
        originals = {name: getattr(fbpca, name) for name in ["pca", "lu", "qr", "svd"]}
        original_uniform = np.random.uniform

        def pca(array, k=6, *args, **kwargs):
            nonlocal first, stage_index
            stage_index += 1
            if stage_index == 1:
                first = {"name": fixture["stages"][0]["name"], "input": array,
                         "center": (array.sum(axis=0) / array.shape[0]).reshape(1, -1),
                         "k": k, "n_iter": kwargs.get("n_iter", 2), "operations": []}
            return originals["pca"](array, k, *args, **kwargs)

        def wrap(kind):
            def operation(array, *args, **kwargs):
                result = originals[kind](array, *args, **kwargs)
                if stage_index == 1:
                    first["operations"].append({"kind": kind, "input": describe(array),
                                                "results": [describe(value) for value in result]})
                return result
            return operation

        def uniform(*args, **kwargs):
            result = original_uniform(*args, **kwargs)
            if stage_index == 1:
                first["uniform"] = result
            return result

        fbpca.pca = pca
        np.random.uniform = uniform
        for name in ["lu", "qr", "svd"]:
            setattr(fbpca, name, wrap(name))
        try:
            native.run_native(source, fixture["config"], fixture["stages"])
        finally:
            for name, function in originals.items():
                setattr(fbpca, name, function)
            np.random.uniform = original_uniform
        write_json(output, {"metadata": metadata, "stage": first})
        outputs.append(str(output))
        if len(outputs) % 25 == 0:
            print(f"PCA first-stage capture {len(outputs)}/{len(paths)}", flush=True)
    if native.file_hash(__file__) != generator_sha:
        raise ValueError("Native capture generator changed during execution")
    write_json(directory / "manifest.json", outputs)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
