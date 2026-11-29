"""Join native-input algorithm and actual-worker results without hiding mismatches.

Frontend cases are skipped when the isolated algorithm matches, or when the
explicit layer output-grid contract differs from native centroid-row removal.
The original strict mismatch status and shape remain recorded in either case.
"""

import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact(value):
    return isinstance(value, dict) and value.get("exact") is True


def sff_actual_binding(row, inputs, native, actual, reference):
    """Bind diagnostic retained-sample claims to the unmodified workflow output."""
    if actual.get("type") != "result":
        return "Actual SFF algorithm did not return an array"
    iterations = row.get("iterationCoefficients", [])
    if not iterations or [i.get("iteration") for i in iterations] != list(range(len(native["iterations"]))):
        return "SFF iteration evidence does not cover every native iteration"
    for i, comparison in enumerate(iterations):
        count = len(native["iterations"][i]["coefficientValues"])
        if (comparison["comparison"].get("actualLength") != count
                or comparison["comparison"].get("expectedLength") != count):
            return "SFF iteration coefficient dimensions differ from native trace"
    if (row["firstFit"].get("iteration") != 0
            or row["lastFit"].get("iteration") != len(iterations) - 1
            or row["firstFit"]["coefficients"] != iterations[0]["comparison"]
            or row["lastFit"]["coefficients"] != iterations[-1]["comparison"]):
        return "SFF first/last coefficient aliases contradict the iteration evidence"
    def finite(value):
        try:
            return math.isfinite(float(value))
        except (ValueError, TypeError):
            return False
    retained = [i for i in range(len(inputs["time"]))
                if all(finite(inputs[field][i]) for field in
                       ("time", "flux", "fluxError", "centroidCol", "centroidRow"))]
    if len(actual["flux"]) != len(inputs["time"]):
        return "Actual SFF output does not preserve the demonstrated original grid"
    if [inputs["time"][i] for i in retained] != native["time"] or native["time"] != reference["time"]:
        return "SFF retained cadence times differ from the native reference"
    if [actual["flux"][i] for i in retained] != native["nativeFlux"] or native["nativeFlux"] != reference["flux"]:
        return "Actual SFF retained flux differs from the native trace/reference"
    retained_set = set(retained)
    if any(value != "NaN" for i, value in enumerate(actual["flux"]) if i not in retained_set):
        return "Actual SFF excluded cadences are not the demonstrated NaN padding"
    return None


def require_availability(case, planned):
    if (case["status"] == "unsupported-source") != (not planned["available"]):
        raise ValueError(f"Unsupported status contradicts planned source availability: {case['id']}")


def validate_comparison_receipt(row, actual, reference):
    """Recheck raw flux equality from the already content-hashed artifacts."""
    if actual["type"] == "error" and row.get("appError") != actual.get("message"):
        raise ValueError(f"Application error contradicts cached worker response: {row['id']}")
    if reference.get("error"):
        expected = "both-error" if actual["type"] == "error" else "upstream-error"
        if row.get("upstreamError") != reference["error"]:
            raise ValueError(f"Upstream error contradicts cached reference: {row['id']}")
    elif actual["type"] == "error":
        expected = "app-error"
    else:
        flux_exact = actual["flux"] == reference["flux"]
        comparison = row.get("flux", {})
        if (comparison.get("exact") != flux_exact
                or comparison.get("actualLength") != len(actual["flux"])
                or comparison.get("expectedLength") != len(reference["flux"])):
            raise ValueError(f"Flux comparison contradicts cached arrays: {row['id']}")
        time = row.get("time", {})
        if (time.get("actualLength") != len(actual["flux"])
                or time.get("expectedLength") != len(reference["time"])
                or time.get("exact") is True and len(actual["flux"]) != len(reference["time"])):
            raise ValueError(f"Time comparison dimensions contradict cached arrays: {row['id']}")
        expected = "exact" if flux_exact and time.get("exact") is True else "mismatch"
    if row["status"] != expected:
        raise ValueError(f"Raw comparison status contradicts cached arrays: {row['id']}")


def load_proof(path, algorithm, kind):
    if path is None:
        return {}, None
    report = json.loads(path.read_text())
    metadata = report.get("metadata", {})
    producers = {
        "sff": [("scripts/lightkurve-parity/regression-closure-replay.ts", report.get("validatorSha256"))],
        "pld": [("scripts/lightkurve-parity/pca-closure-run.ts", metadata.get("actualRunnerSha256")),
                ("scripts/lightkurve-parity/pca-closure-native.py", metadata.get("controlGeneratorSha256"))],
        "pca": [("scripts/lightkurve-parity/pca-closure-first.ts", metadata.get("generatorSha256")),
                ("scripts/lightkurve-parity/pca-closure-first-reference.py", metadata.get("nativeGeneratorSha256"))],
    }[kind]
    for producer, expected in producers:
        if expected != digest(Path(producer)):
            raise ValueError(f"Stale evidence producer {producer}: {path}")
    for key in ("matrixSha256", "applicationSourceHashes"):
        if report.get(key) != algorithm[key]:
            raise ValueError(f"Stale {path}: {key} differs from algorithm report")
    dependencies = report.get("portableDependencies", report.get("metadata", {}).get("portableDependencies", {}))
    if not dependencies:
        raise ValueError(f"Missing portable numerical dependency identities in {path}")
    for name, dependency in dependencies.items():
        if (digest(Path(dependency["packagePath"])) != dependency["packageSha256"]
                or digest(Path(dependency["entrypointPath"])) != dependency["entrypointSha256"]):
            raise ValueError(f"Portable dependency changed: {name} in {path}")
    rows = report.get("results", [])
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate proof case in {path}")
    return {row["id"]: row for row in rows}, {"path": str(path), "sha256": digest(path),
                                            "portableDependencies": dependencies}


def proof_identity(row, case, cache):
    for field in ("sourceSha256", "referenceKey", "referenceSha256"):
        if row.get(field) != case.get(field):
            return f"proof {field} differs from exact-comparison receipt"
    if row.get("config") != case["config"]:
        return "proof config differs"
    reference = cache / "references" / (row["referenceKey"] + ".json")
    if digest(reference) != row["referenceSha256"]:
        return "cached reference content changed"
    if case["method"] == "sff":
        source = Path(row["prestageInputPath"])
        if digest(source) != row["prestageInputSha256"]:
            return "exported native SFF inputs changed"
        trace = cache / "regression-closure-native" / (case["id"] + ".json.gz")
        if digest(trace) != row["nativeTraceSha256"]:
            return "native SFF trace changed"
        native = json.loads(gzip.decompress(trace.read_bytes()))
        actual = json.loads((cache / "workflows/actual-algorithm" / (case["id"] + ".json")).read_text())
        problem = sff_actual_binding(row, json.loads(source.read_text()), native, actual,
                                     json.loads(reference.read_text()))
        if problem:
            return problem
    else:
        actual = cache / "pca-closure" / (case["id"] + ".actual.json")
        if digest(actual) != row["actualSha256"]:
            return "PLD diagnostic production output changed"
        captured = json.loads(actual.read_text())
        captured_flux = next(run["flux"] for run in captured["runs"] if run["mode"] == "actual")
        actual_flux = json.loads((cache / "workflows/actual-algorithm" / (case["id"] + ".json")).read_text())["flux"]
        if captured_flux != actual_flux:
            return "PLD diagnostic flux array differs from the actual algorithm-worker result"
        comparison = row["controls"]["actualFinal"]
        for field in ("exact", "mismatches", "maxAbsoluteError"):
            if comparison.get(field) != case["flux"].get(field):
                return f"PLD diagnostic and actual final {field} differ"
    return None


def sff_evidence(row):
    stage = row.get("earliestDivergence")
    if stage not in ("none", "frontend-cadence-grid", "linear-solve"):
        return "unclosed SFF boundary"
    first = row["firstFit"]
    iterations = row.get("iterationCoefficients", [])
    if (not iterations or first["coefficients"] != iterations[0]["comparison"]
            or row["lastFit"]["coefficients"] != iterations[-1]["comparison"]):
        return "SFF first/last coefficient aliases contradict the iteration evidence"
    for field in ("normal", "target", "design", "flux", "errors", "priorMu", "priorSigma"):
        if not exact(first.get(field)):
            return f"SFF firstFit.{field} is not exact"
    coefficients_exact = bool(iterations) and all(exact(i["comparison"]) for i in iterations)
    if row.get("iterationCoefficientsExact") != coefficients_exact:
        return "SFF iteration coefficient summary contradicts its comparisons"
    if (stage == "linear-solve") == coefficients_exact:
        return "SFF divergent stage contradicts its coefficient comparisons"
    if (stage == "frontend-cadence-grid") != (coefficients_exact and row.get("frontendCadenceGridSkip")):
        return "SFF divergent stage contradicts its cadence-grid contract"
    if not row.get("nativeArrayOracleExact") or not row.get("iterationMasksExact"):
        return "SFF oracle replay or iteration masks differ"
    for field in ("normal", "target"):
        if not exact(row["lastFit"].get(field)):
            return f"SFF lastFit.{field} is not exact in native-coefficient replay"
    models = row["modelWithNativeCoefficients"]
    if not exact(models["full"]) or not exact(models["finalFlux"]):
        return "SFF supplied-native-coefficient final model/flux differs"
    if not models["components"] or not all(exact(c["comparison"]) for c in models["components"]):
        return "SFF component model product differs"
    replay = row["nativeCoefficientReplay"]
    if not exact(replay["flux"]) or not exact(replay["fitMask"]):
        return "SFF full production replay fails after coefficient-only substitution"
    if replay.get("iterations") != len(iterations) or replay.get("coefficientSubstitutionRequired") != (not coefficients_exact):
        return "SFF replay coefficient-substitution receipt contradicts its comparisons"
    for controls in [row["firstFitSolverControls"], *row["solverControls"].values()]:
        if not exact(controls["dgesv"]) or not exact(controls["dgetrsWithDgesvFactors"]):
            return "SFF native DGESV control fails"
    return None


def pld_evidence(row):
    if not row.get("nativeReplayExact") or not row.get("nativeWithTsPcaCoefficientsModelsExact"):
        return "PLD native replay or final causal reconstruction fails"
    if not exact(row["controls"]["nativeWithJsPcaAndCoefficientsVsActualJs"]):
        return "PLD model products or downstream flux still differ after coefficient-only substitution"
    if not row.get("sameTsBasisDesignExact"):
        return "PLD same-basis full designs differ"
    systems = row.get("regressionSystems", [])
    if not systems or not all(exact(s["precision"]) and exact(s["target"]) and s["maskExact"] for s in systems):
        return "PLD same-basis regression assembly or iteration mask differs"
    stage = row.get("firstDivergentStage", "")
    coefficients_exact = all(exact(s["coefficients"]) for s in systems)
    if stage.startswith("pca:"):
        if not any(value is False for value in row.get("pcaStagesExact", [])):
            return "PLD claimed PCA divergence without differing PCA output"
    elif stage == "none":
        if not all(row.get("pcaStagesExact", [])) or not coefficients_exact:
            return "PLD claimed no divergence despite differing PCA or coefficients"
    elif stage != "linear-solve":
        return "PLD earliest divergent stage is not isolated"
    elif coefficients_exact:
        return "PLD claimed solve divergence without differing coefficients"
    return None


def pca_kernel_evidence(row, case, proof, cache):
    if row is None:
        return "Missing per-case first internal PCA kernel control"
    if row.get("sourceSha256") != case["sourceSha256"] or row.get("rawInputSha256") != case["sourceSha256"]:
        return "PCA kernel source identity differs"
    for field in ("config", "referenceKey", "referenceSha256"):
        if row.get(field) != case[field]:
            return f"PCA kernel {field} differs"
    if row.get("firstStage") != proof["firstDivergentStage"].split(":", 1)[1]:
        return "PCA kernel receipt describes a different PCA stage"
    native = cache / "pca-first-stage" / (case["id"] + ".json")
    if digest(native) != row.get("nativeArtifactSha256"):
        return "Native first-PCA trace changed"
    if not row.get("upstreamKernelComparisonsExact") or not row.get("firstKernelInputExact"):
        return "PCA operations before the identified kernel are not exact"
    output = row.get("firstKernelOutput", {})
    if output.get("exact") is not False or not output.get("inputExact"):
        return "PCA kernel divergence is not isolated on identical input"
    kernel = row.get("firstDivergentKernel")
    if kernel != "svd:dgesdd":
        return "PCA first divergent kernel is not identified"
    for op in row["operations"]:
        for left, right, flag in (("actualInputSha256", "nativeInputSha256", "inputExact"),
                                  ("actualOutputSha256", "nativeOutputSha256", "resultExact")):
            if not all(isinstance(op.get(k), str) and len(op[k]) == 64 for k in (left, right)):
                return "PCA operation is missing numeric array hashes"
            if op[flag] != (op[left] == op[right]):
                return "PCA operation comparison flag contradicts its array hashes"
        if op["nativeKind"] != op["kind"]:
            return "PCA operation kinds differ"
    first = next((op for op in row["operations"] if not op["resultExact"]), None)
    if first is None or not first["inputExact"] or first["kind"] != kernel.split(":")[0]:
        return "PCA operation trace does not support its first divergent kernel"
    if (row["firstDivergentOperationIndex"] != first["index"]
            or output.get("actualSha256") != first["actualOutputSha256"]
            or output.get("nativeSha256") != first["nativeOutputSha256"]):
        return "PCA first-kernel aliases contradict the detailed operation trace"
    if any(not op["inputExact"] or not op["resultExact"] for op in row["operations"][:row["operations"].index(first)]):
        return "PCA trace has an earlier unresolved operation"
    return None


def unique_cases(report, expected, name):
    rows = report["results"]
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError(f"{name} is filtered, incomplete, or contains duplicate case IDs")
    return {row["id"]: row for row in rows}


def frontend_paths(case, algorithm_storage, worker_storage):
    paths = []
    if algorithm_storage["pixelErrors"] != worker_storage["pixelErrors"]:
        paths.append("FitsPixelFrames.errors")
    if algorithm_storage["pixelValues"] != worker_storage["pixelValues"]:
        paths.append("FitsPixelFrames.values")
    if case["method"] == "sff":
        if case["config"]["inputSource"] == "tpf":
            if algorithm_storage["pixelValues"] == "Float32Array":
                paths.extend(["SffInput.flux <- SapResult.flux", "SffInput.fluxError <- SapResult.fluxError"])
        else:
            selected = case["config"]["seriesName"]
            native = next(s for s in algorithm_storage["series"] if s["name"] == selected)
            worker = next(s for s in worker_storage["series"] if s["name"] == selected)
            for field in ("flux", "fluxError"):
                if native[field] != worker[field]:
                    paths.append(f"FluxSeries[name={selected}].{field}")
    return paths


def classify(algorithm, worker, evidence=None, boundary_paths=(), frontend_replay_exact=False):
    if algorithm["status"] == "unsupported-source":
        return "skipped-unsupported"
    if algorithm["status"] == "exact":
        if worker["status"] == "exact":
            return "verified"
        if (worker["status"] == "app-error" and algorithm["config"].get("apertureMask") == "empty"
                and "zero pixels" in worker.get("appError", "")):
            return "skipped-frontend"
        if (worker["status"] == "mismatch" and worker.get("time", {}).get("exact")
                and boundary_paths and frontend_replay_exact):
            return "skipped-frontend-input-precision"
        return "unresolved-frontend"
    time = algorithm.get("time", {})
    flux = algorithm.get("flux", {})
    if (algorithm["method"] == "sff" and evidence is not None
            and evidence.get("earliestDivergence") == "frontend-cadence-grid"
            and evidence.get("iterationCoefficientsExact") and evidence.get("frontendCadenceGridSkip")
            and evidence.get("originalCadenceCount") == time.get("actualLength")
            and evidence.get("nativeCadenceCount") == time.get("expectedLength")
            and time.get("actualLength", 0) > time.get("expectedLength", 0)
            and flux.get("actualLength") == time.get("actualLength")
            and flux.get("expectedLength") == time.get("expectedLength")):
        return "skipped-frontend-shape"
    if (algorithm.get("upstreamError") == "IndexError: list index out of range"
            and algorithm["config"].get("breakindex") == []):
        return "skipped-upstream-bug"
    if algorithm["status"] == "both-error":
        return "both-reject"
    return "unresolved-algorithm" if algorithm["status"] == "mismatch" else "unresolved-algorithm-error"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pld-closure", type=Path)
    parser.add_argument("--regression-closure", type=Path)
    parser.add_argument("--pca-kernels", type=Path)
    parser.add_argument("--frontend-inputs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache/lightkurve-parity"))
    args = parser.parse_args()
    algorithm = json.loads(args.algorithm.read_text())
    worker = json.loads(args.worker.read_text())
    baseline = json.loads(args.baseline.read_text())
    frontend = json.loads(args.frontend_inputs.read_text())
    if algorithm.get("target") != "algorithm" or worker.get("target") != "worker":
        raise ValueError("Expected distinct native-input algorithm and actual-worker reports")
    if algorithm["matrixSha256"] != worker["matrixSha256"]:
        raise ValueError("Worker and algorithm reports use different matrices")
    if algorithm["applicationSourceHashes"] != worker["applicationSourceHashes"]:
        raise ValueError("Worker and algorithm reports tested different implementations")
    if not algorithm.get("harnessSourceHashes") or algorithm["harnessSourceHashes"] != worker.get("harnessSourceHashes"):
        raise ValueError("Worker and algorithm reports tested different or unidentified harnesses")
    for field in ("matrixSha256", "applicationSourceHashes", "harnessSourceHashes"):
        if frontend.get(field) != algorithm[field]:
            raise ValueError(f"Frontend-input replay {field} differs")
    if frontend.get("target") != "frontend-inputs":
        raise ValueError("Expected an actual frontend-input algorithm replay")
    if frontend.get("inputStorage") != worker.get("inputStorage"):
        raise ValueError("Frontend-input replay did not use the worker's input storage")
    if baseline.get("matrixSha256") != algorithm["matrixSha256"]:
        raise ValueError("Historical baseline used a different matrix")
    plan = json.loads((args.cache / "workflows/plan.json").read_text())
    reference_index = json.loads((args.cache / "workflows/reference-index.json").read_text())
    if plan["matrixSha256"] != algorithm["matrixSha256"] or reference_index["matrixSha256"] != algorithm["matrixSha256"]:
        raise ValueError("Cached workflow plan or reference index differs from reports")
    if any(report.get("referenceEnvironment") != reference_index["environment"] for report in (algorithm, worker, frontend)):
        raise ValueError("Reports disagree about the native reference environment")
    if digest(Path("scripts/lightkurve-parity/reference.py")) != reference_index["environment"]["oracleSha256"]:
        raise ValueError("Cached oracle implementation changed")
    sources = {source["id"]: source for source in plan["sources"]}
    for source in algorithm["sources"]:
        if digest(Path(sources[source["id"]]["path"])) != source["sha256"]:
            raise ValueError(f"Cached FITS source changed: {source['id']}")
    for path, expected in algorithm["applicationSourceHashes"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Current application source differs from reports: {path}")
    for path, expected in algorithm["harnessSourceHashes"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Current parity harness differs from reports: {path}")
    pld_proofs, pld_receipt = load_proof(args.pld_closure, algorithm, "pld")
    sff_proofs, sff_receipt = load_proof(args.regression_closure, algorithm, "sff")
    pca_proofs, pca_receipt = load_proof(args.pca_kernels, algorithm, "pca")
    planned_ids = {case["id"] for case in plan["cases"]}
    planned_cases = {case["id"]: case for case in plan["cases"]}
    unique_cases(algorithm, planned_ids, "algorithm report")
    worker_cases = unique_cases(worker, planned_ids, "worker report")
    frontend_cases = unique_cases(frontend, planned_ids, "frontend-input report")
    before = unique_cases(baseline, planned_ids, "baseline report")
    algorithm_storage = {s["dataset"]: s for s in algorithm["inputStorage"]}
    worker_storage = {s["dataset"]: s for s in worker["inputStorage"]}
    cases = []
    for case in algorithm["results"]:
        require_availability(case, planned_cases[case["id"]])
        for field in ("dataset", "config"):
            if case.get(field) != planned_cases[case["id"]][field]:
                raise ValueError(f"Report {field} differs from the enumerated workflow: {case['id']}")
        if case["method"] != case["config"]["method"] or case["sourceSha256"] != sources[case["dataset"]]["sha256"]:
            raise ValueError(f"Report method or source differs from the enumerated workflow: {case['id']}")
        actual_worker = worker_cases[case["id"]]
        frontend_case = frontend_cases[case["id"]]
        require_availability(actual_worker, planned_cases[case["id"]])
        require_availability(frontend_case, planned_cases[case["id"]])
        for field in ("dataset", "method", "config", "sourceSha256", "referenceKey", "referenceSha256"):
            if actual_worker.get(field) != case.get(field):
                raise ValueError(f"Algorithm and worker {field} differ: {case['id']}")
            if frontend_case.get(field) != case.get(field):
                raise ValueError(f"Algorithm and frontend-input replay {field} differ: {case['id']}")
        artifacts = {}
        if case["status"] != "unsupported-source":
            if case["referenceKey"] != reference_index["cases"][case["id"]]:
                raise ValueError(f"Reference identity changed: {case['id']}")
            for target, receipt in (("actual-algorithm", case), ("actual", actual_worker),
                                    ("actual-frontend-inputs", frontend_case)):
                artifact = args.cache / "workflows" / target / (case["id"] + ".json")
                if digest(artifact) != receipt["actualArtifactSha256"]:
                    raise ValueError(f"Cached {target} artifact changed: {case['id']}")
                artifacts[target] = json.loads(artifact.read_text())
            reference = args.cache / "references" / (case["referenceKey"] + ".json")
            if digest(reference) != case["referenceSha256"]:
                raise ValueError(f"Cached reference content changed: {case['id']}")
            native_reference = json.loads(reference.read_text())
            for target, receipt in (("actual-algorithm", case), ("actual", actual_worker),
                                    ("actual-frontend-inputs", frontend_case)):
                validate_comparison_receipt(receipt, artifacts[target], native_reference)
        proof = (pld_proofs if case["method"] == "pld" else sff_proofs).get(case["id"])
        problem = "No current per-case causal evidence" if proof is None else None
        if proof is not None:
            problem = proof_identity(proof, case, args.cache)
            if problem is None:
                problem = pld_evidence(proof) if case["method"] == "pld" else sff_evidence(proof)
            if problem is None and case["method"] == "pld" and proof["firstDivergentStage"].startswith("pca:"):
                problem = pca_kernel_evidence(pca_proofs.get(case["id"]), case, proof, args.cache)
        accepted = proof if problem is None else None
        boundary_paths = frontend_paths(case, algorithm_storage[case["dataset"]], worker_storage[case["dataset"]])
        bridge = artifacts.get("actual-frontend-inputs", {})
        actual = artifacts.get("actual", {})
        frontend_replay_exact = (bridge.get("type") == "result" and actual.get("type") == "result"
                                 and bridge["flux"] == actual["flux"])
        disposition = classify(case, actual_worker, accepted, boundary_paths, frontend_replay_exact)
        if accepted is not None and not case["time"]["exact"] and disposition != "skipped-frontend-shape":
            disposition = "unresolved-time-array"
            problem = "Native time array differs outside the demonstrated centroid-row contract"
        if disposition == "skipped-frontend" and any(v != "NaN" for v in artifacts["actual-algorithm"]["flux"]):
            disposition = "unresolved-frontend"
            problem = "Empty-aperture layer guard did not receive an all-NaN numerical result"
        worker_disposition = None
        worker_vs_algorithm = None
        if accepted is not None or case["status"] == "exact" and actual_worker["status"] in ("exact", "mismatch"):
            a, w = artifacts["actual-algorithm"], artifacts["actual"]
            if w["type"] != "result":
                disposition = "unresolved-worker"
                problem = "Worker failed although the isolated algorithm returned an array"
            else:
                worker_vs_algorithm = len(a["flux"]) == len(w["flux"]) and all(x == y for x, y in zip(a["flux"], w["flux"]))
                if worker_vs_algorithm:
                    worker_disposition = "same-array-as-isolated-algorithm"
                else:
                    if boundary_paths and frontend_replay_exact:
                        worker_disposition = "skipped-frontend-input-precision"
                    else:
                        disposition = "unresolved-worker"
                        problem = "Worker and algorithm arrays differ without an exact frontend-input replay at the identified storage boundary"
        reasons = []
        if accepted is not None:
            if proof.get("firstDivergentStage", "").startswith("pca:"):
                kernel = pca_proofs[case["id"]]["firstDivergentKernel"]
                reasons.append("remaining-pca-" + kernel.split(":")[0])
            if (proof.get("firstDivergentStage") == "linear-solve"
                    or proof.get("earliestDivergence") == "linear-solve"):
                reasons.append("remaining-linear-solve")
        if worker_disposition == "skipped-frontend-input-precision":
            reasons.append("frontend-input-precision")
        if disposition == "skipped-frontend":
            reasons.insert(0, "layer-rejects-nonfinite-flux")
        elif disposition == "skipped-frontend-shape":
            reasons.insert(0, "layer-original-cadence-grid")
        elif disposition == "both-reject":
            reasons.append("both-runtimes-reject")
        elif disposition == "skipped-upstream-bug":
            reasons.append("upstream-empty-breakindex-bug")
        elif disposition == "skipped-unsupported":
            reasons.append("missing-required-source-data")
        elif disposition == "verified":
            reasons.append("exact-flux-and-time")
        cases.append({"id": case["id"], "dataset": case["dataset"], "method": case["method"],
                      "disposition": disposition, "reasonCodes": reasons,
                      "evidenceCaseId": case["id"] if accepted is not None else None,
                      "evidenceProblem": problem if disposition.startswith("unresolved") else None,
                      "workerDisposition": worker_disposition,
                      "workerVsAlgorithmFluxExact": worker_vs_algorithm,
                      "frontendInputReplayFluxExact": frontend_replay_exact if actual.get("type") == "result" else None,
                      "actualSffRetainedFluxExact": True if accepted is not None and case["method"] == "sff" else None,
                      "frontendBoundaryPaths": boundary_paths,
                      "baselineWorkerStatus": before[case["id"]]["status"],
                      "algorithmStatus": case["status"], "workerStatus": actual_worker["status"],
                      "upstreamError": case.get("upstreamError"),
                      "workerError": actual_worker.get("appError"),
                      "algorithmLength": case.get("flux", {}).get("actualLength"),
                      "nativeLength": case.get("flux", {}).get("expectedLength"),
                      "algorithmMaxAbsoluteError": case.get("flux", {}).get("maxAbsoluteError"),
                      "workerMaxAbsoluteError": actual_worker.get("flux", {}).get("maxAbsoluteError")})
    unresolved = sum(c["disposition"].startswith("unresolved") for c in cases)
    output = {"schemaVersion": 3, "matrixSha256": algorithm["matrixSha256"],
              "validatorSha256": digest(Path(__file__)),
              "applicationSourceHashes": algorithm["applicationSourceHashes"],
              "harnessSourceHashes": algorithm["harnessSourceHashes"],
              "algorithmReport": {"path": str(args.algorithm), "sha256": digest(args.algorithm)},
              "workerReport": {"path": str(args.worker), "sha256": digest(args.worker)},
              "baselineReport": {"path": str(args.baseline), "sha256": digest(args.baseline)},
              "frontendInputReport": {"path": str(args.frontend_inputs), "sha256": digest(args.frontend_inputs)},
              "evidenceReports": [r for r in (pld_receipt, sff_receipt, pca_receipt) if r is not None],
              "unresolvedCases": unresolved,
              "meaning": "Raw array mismatch statuses are preserved. Frontend input-precision skips require an exact production-library replay of the actual worker array with frontend input storage. A diagnosed but still differing numerical algorithm remains unresolved; identifying a native kernel is not a parity pass or proof that it cannot be fixed.",
              "counts": dict(collections.Counter(c["disposition"] for c in cases)),
              "workerBoundaryCounts": dict(collections.Counter(c["workerDisposition"] for c in cases if c["workerDisposition"])),
              "baselineWorkerCounts": baseline["counts"], "workerCounts": worker["counts"],
              "algorithmCounts": algorithm["counts"], "cases": cases}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "cases"}, indent=2))
    return 1 if unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
