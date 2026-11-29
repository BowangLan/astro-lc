"""Deduplicate native DGESV controls for all SFF first and final fits.

Read existing v3 native regression traces only. Every trace is bound to its
cached source, numerical input, and oracle. Each distinct binary64 (A,B) tuple
is solved once, with LU/pivots/coefficients cached for portable kernel replay.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lapack

from reference import ROOT, environment, write_json


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    cache = ROOT / ".cache/lightkurve-parity"
    directory = cache / "lu-all-actual"
    (directory / "systems").mkdir(parents=True, exist_ok=True)
    plan = json.loads((cache / "workflows/plan.json").read_text())
    reference_index = json.loads((cache / "workflows/reference-index.json").read_text())
    input_index = {item["id"]: item for item in json.loads((cache / "sff-prestage-audit/manifest.json").read_text())}
    cases = {case["id"]: case for case in plan["cases"]}
    sources = {source["id"]: source for source in plan["sources"]}
    native_environment = environment()
    if native_environment != reference_index["environment"]:
        raise ValueError("Native runtime differs from the unchanged oracle capture")
    generator_sha = digest(Path(__file__).read_bytes())
    file_hashes = {}

    def file_hash(path):
        key = str(path)
        if key not in file_hashes:
            file_hashes[key] = digest(Path(path).read_bytes())
        return file_hashes[key]

    systems, bindings = {}, []
    trace_paths = sorted((cache / "regression-closure-native").glob("*.json.gz"))
    for trace_index, trace_path in enumerate(trace_paths):
        trace = json.loads(gzip.decompress(trace_path.read_bytes()))
        case_id = trace["id"]
        if trace["schemaVersion"] != 3 or not trace["nativeArrayOracleExact"]:
            raise ValueError(f"Unverified native regression trace: {case_id}")
        if trace["matrixSha256"] != plan["matrixSha256"]:
            raise ValueError(f"Stale workflow matrix: {case_id}")
        source = sources[cases[case_id]["dataset"]]
        input_path = input_index[case_id]["inputPath"]
        reference_key = reference_index["cases"][case_id]
        reference_path = cache / "references" / (reference_key + ".json")
        if trace["inputSha256"] != file_hash(input_path) or trace["referenceSha256"] != file_hash(reference_path):
            raise ValueError(f"Stale input/oracle trace binding: {case_id}")
        common = {
            "id": case_id, "dataset": cases[case_id]["dataset"], "config": trace["config"],
            "sourceSha256": source["sha256"], "rawInputSha256": file_hash(source["path"]),
            "inputSha256": trace["inputSha256"], "referenceKey": reference_key,
            "referenceSha256": trace["referenceSha256"], "traceSchemaVersion": 3,
            "nativeTracePath": str(trace_path.relative_to(ROOT)), "nativeTraceSha256": file_hash(trace_path),
        }
        for phase, fit in [("first", trace["firstFit"]), ("last", trace)]:
            normal = np.asarray(fit["normal"], dtype="<f8", order="C")
            target = np.asarray(fit["target"], dtype="<f8", order="C")
            expected = np.asarray(fit["coefficients"], dtype="<f8")
            n = len(target)
            key = digest(n.to_bytes(8, "little") + normal.tobytes() + target.tobytes())
            output = directory / "systems" / (key + ".json.gz")
            if key not in systems:
                metadata = {"cacheVersion": 1, "tupleSha256": key, "n": n,
                            "generatorSha256": generator_sha, "nativeEnvironment": native_environment}
                existing = json.loads(gzip.decompress(output.read_bytes())) if output.exists() else None
                if existing is not None and existing.get("metadata") == metadata:
                    native_coefficients = np.asarray(existing["nativeCoefficients"])
                else:
                    lu, pivots, native_coefficients, info = lapack.dgesv(np.array(normal, order="F"), target.copy())
                    if info != 0:
                        raise ValueError(f"Native DGESV failed: {case_id}/{phase}, info={info}")
                    payload = {"metadata": metadata, "n": n, "normal": normal.tolist(),
                               "target": target.tolist(), "nativeDgesvLu": lu.tolist(),
                               "nativeDgesvPivots": pivots.tolist(),
                               "nativeCoefficients": native_coefficients.tolist(),
                               "pivotIndexBase": 0, "pivotMeaning": "incremental LAPACK row swaps"}
                    output.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
                systems[key] = {"tupleSha256": key, "n": n, "path": str(output.relative_to(ROOT)),
                                "sha256": file_hash(output), "users": []}
            else:
                native_coefficients = np.asarray(json.loads(gzip.decompress(output.read_bytes()))["nativeCoefficients"])
            if not np.array_equal(native_coefficients, expected):
                raise ValueError(f"Native DGESV replay differs from cached coefficients: {case_id}/{phase}")
            systems[key]["users"].append({"id": case_id, "phase": phase})
            bindings.append({**common, "phase": phase, "tupleSha256": key, "n": n,
                             "nativeDgesvReplayExact": True,
                             "coefficientMaskSha256": digest(np.asarray(fit["coefficientMask"], dtype="u1").tobytes())})
        if (trace_index + 1) % 50 == 0:
            print(f"Native LU corpus {trace_index + 1}/{len(trace_paths)} cases; {len(systems)} unique tuples", flush=True)
    if digest(Path(__file__).read_bytes()) != generator_sha:
        raise ValueError("Native corpus generator changed during capture")
    report = {"schemaVersion": 1, "matrixSha256": plan["matrixSha256"],
              "metadata": {"generatorSha256": generator_sha, "nativeEnvironment": native_environment,
                           "referenceIndexSha256": file_hash(cache / "workflows/reference-index.json")},
              "sourceCases": len(trace_paths), "caseFitBindings": len(bindings),
              "uniqueSystems": len(systems), "systems": list(systems.values()), "bindings": bindings}
    write_json(directory / "manifest.json", report)
    print(f"Captured {len(systems)} unique systems for {len(bindings)} native case/fit bindings", flush=True)


if __name__ == "__main__":
    main()
