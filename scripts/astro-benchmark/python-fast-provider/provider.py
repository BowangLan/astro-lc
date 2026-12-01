"""Python + PyO3 Rust hot-path benchmark provider.

One request/response JSON document per process on stdin/stdout.
Ported kernels live in isolated fast-anything projects under ops/<op>/.
Binning and transit helpers use a hand-written binding over the shared Rust kernel.
"""

from __future__ import annotations

import json
import math
import os
import platform
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from benchmark_timing import measure_benchmark

SUPPORTED_OPS = {
    "workflow.transit",
    "lightcurve.bin",
    "correctors.pld",
    "correctors.sff",
    "correctors.cbv",
    "lightcurve.flatten",
    "periodogram.bls",
    "periodogram.lomb-scargle",
}


def decode_float_list(descriptor: dict) -> tuple[list[float], bool]:
    dtype = descriptor["dtype"]
    is_f32 = dtype == "float32"
    raw = descriptor["values"]
    if is_f32:
        out = [
            math.nan if v is None else struct.unpack("<f", struct.pack("<f", float(v)))[0]
            for v in raw
        ]
    else:
        out = [math.nan if v is None else float(v) for v in raw]
    return out, is_f32


def decode_int_list(descriptor: dict) -> list[int]:
    return [int(v) for v in descriptor["values"]]


def encode_validation_values(values) -> list:
    result = []
    for raw in values:
        v = float(raw)
        if math.isnan(v):
            result.append("NaN")
        elif math.isinf(v):
            result.append("+Infinity" if v > 0 else "-Infinity")
        elif v == 0.0 and math.copysign(1.0, v) < 0:
            result.append("-0")
        else:
            result.append(v)
    return result


def load_op_module(op_dir_name: str, module_name: str):
    op_dir = str(HERE / "ops" / op_dir_name)
    if op_dir not in sys.path:
        sys.path.insert(0, op_dir)
    module = __import__(module_name)
    if not os.environ.get("FAST_ANYTHING_DISABLE"):
        core_name = {
            "transit": "transit_from_flattened_core",
            "bin": "bin_lightcurve_core",
            "pld": "pld_extract_core", "sff": "sff_correct_core",
            "cbv": "cbv_gaussian_prior_core", "flatten": "flatten_lightcurve_core",
            "bls": "bls_search_core", "lomb_scargle": "lomb_scargle_core",
        }[op_dir_name]
        if not getattr(module, core_name).__module__.startswith("fa_"):
            raise RuntimeError(
                f"Native extension for {op_dir_name} is unavailable. "
                "Run python scripts/astro-benchmark/build_native.py, or explicitly "
                "set FAST_ANYTHING_DISABLE=1 to measure the Python implementation."
            )
    return module


def prepare_callable(data: dict, case: dict):
    op = case["operation"]
    options = dict(case.get("options", {}))

    if op == "workflow.transit":
        return load_op_module("transit", "transit_core").prepare_benchmark_callable(data, options)
    if op == "lightcurve.bin":
        return load_op_module("bin", "bin_core").prepare_benchmark_callable(data, options)
    if op == "correctors.pld":
        mod = load_op_module("pld", "pld_core")
        return mod.prepare_benchmark_callable(data, options)
    if op == "correctors.sff":
        mod = load_op_module("sff", "sff_core")
        return mod.prepare_benchmark_callable(data, options)
    if op == "correctors.cbv":
        mod = load_op_module("cbv", "cbv_core")
        return mod.prepare_benchmark_callable(data, options)
    if op == "lightcurve.flatten":
        mod = load_op_module("flatten", "flatten_core")
        return mod.prepare_benchmark_callable(data, options)
    if op == "periodogram.bls":
        mod = load_op_module("bls", "bls_core")
        return mod.prepare_benchmark_callable(data, options)
    if op == "periodogram.lomb-scargle":
        mod = load_op_module("lomb_scargle", "lomb_scargle_core")
        return mod.prepare_benchmark_callable(data, options)
    raise ValueError(f"Unsupported operation: {op}")


def summarize_output(operation: str, output: dict) -> dict:
    if operation.startswith("periodogram."):
        power = output["power"]
        finite = sum(1 for v in power if math.isfinite(v))
        if not power or finite == 0:
            raise ValueError("Periodogram returned no finite power values.")
        return {"trialCount": len(power), "finitePower": finite}
    flux = output["binned"]["flux"] if operation == "workflow.transit" else output["flux"]
    finite = 0
    flux_sum = 0.0
    for v in flux:
        if math.isfinite(v):
            finite += 1
            flux_sum += v
    if finite == 0:
        raise ValueError("Algorithm returned no finite flux samples.")
    return {"samples": len(flux), "finiteFlux": finite, "fluxSum": flux_sum}


def canonical_output(operation: str, output: dict) -> dict:
    fields: dict = {}
    if operation == "workflow.transit":
        for stage in ("flattened", "masked", "clipped", "folded"):
            for name in ("time", "flux", "fluxError", "sourceIndices"):
                fields[f"{stage}.{name}"] = encode_validation_values(output[stage][name])
        fields["folded.originalTime"] = encode_validation_values(output["folded"]["originalTime"])
        for name in ("period", "epoch"):
            fields[name] = encode_validation_values([output["folded"][name]])
        for name, values in canonical_output("lightcurve.bin", output["binned"])["fields"].items():
            fields[f"binned.{name}"] = values
    elif operation == "lightcurve.bin":
        for name in ("time", "flux", "fluxError", "counts", "memberOffsets", "memberSourceIndices"):
            fields[name] = encode_validation_values(output[name])
        for name in ("binStart", "binSize"):
            fields[name] = encode_validation_values([output[name]])
    elif operation.startswith("periodogram."):
        period = output["period"]
        order = sorted(range(len(period)), key=lambda i: period[i])
        fields["period"] = encode_validation_values([period[i] for i in order])
        fields["power"] = encode_validation_values([output["power"][i] for i in order])
        if operation == "periodogram.bls":
            fields["transitTime"] = encode_validation_values([output["transitTime"][i] for i in order])
            fields["duration"] = encode_validation_values([output["duration"][i] for i in order])
    else:
        fields["flux"] = encode_validation_values(output["flux"])
        fields["fluxError"] = encode_validation_values(output["fluxError"])
        if operation == "lightcurve.flatten":
            fields["trend"] = encode_validation_values(output["trend"])
    return {"schemaVersion": 1, "fields": fields}


def provider_meta(operation: str | None = None) -> dict:
    disabled = bool(os.environ.get("FAST_ANYTHING_DISABLE"))
    provider = {
        "id": "python-fast",
        "version": "0.1.0" + ("-purepy" if disabled else "-fast-anything"),
        "runtime": f"CPython {platform.python_version()} + fast-anything PyO3",
        "timingBoundary": "Python API with fast-anything PyO3 Rust hot-path ports; excludes JSON decoding and process startup",
    }
    if operation in {"lightcurve.bin", "workflow.transit"}:
        provider["version"] = "0.1.0-purepy" if disabled else "0.1.0-pyo3+" + load_op_module("bin", "bin_core").implementation_version()
        provider["runtime"] = (
            f"CPython {platform.python_version()} reference" if disabled
            else f"CPython {platform.python_version()} + PyO3 {operation}"
        )
        provider["timingBoundary"] = (
            "All five known-period stages and stage-output construction, including Python/PyO3 list conversions; decoding and input preparation excluded"
            if operation == "workflow.transit" else
            "bin Python API including list conversion and PyO3 result construction; folding is prepared outside timing"
        )
    return provider


def operation_notes(operation: str) -> list[str]:
    disabled = bool(os.environ.get("FAST_ANYTHING_DISABLE"))
    if operation == "workflow.transit":
        if disabled:
            return ["Explicit pure Python transit reference; no automatic native fallback."]
        return ["Existing compiled fa_flatten_core_flatten_lightcurve_core plus fa_bin_core_bin_lightcurve_core selection/fold/bin helpers; exact source values decoded into float64 inputs outside timing."]
    if operation == "lightcurve.bin":
        if disabled:
            return ["Explicit pure Python bin reference; folding is prepared outside timing."]
        return ["Hand-written bin binding over the shared Rust kernel; folding is prepared outside timing."]
    return ["Python provider with hot functions ported to Rust PyO3 via EL4CTEO/fast-anything."]


def main() -> int:
    request = None
    provider = provider_meta()
    try:
        request = json.load(sys.stdin)
        if request.get("schemaVersion") != 1:
            raise ValueError("Unsupported schemaVersion.")
        case = request["case"]
        op = case["operation"]
        provider = provider_meta(op)
        if op not in SUPPORTED_OPS:
            print(
                json.dumps(
                    {
                        "schemaVersion": 1,
                        "provider": provider,
                        "caseId": case["id"],
                        "status": "unsupported",
                        "reason": f"Operation {op} is not implemented by python-fast.",
                    }
                )
            )
            return 0
        t0 = time.perf_counter_ns()
        with open(request["datasetPath"], encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("id") != case.get("datasetId"):
            raise ValueError("Case datasetId does not match dataset.id.")
        fn = prepare_callable(data, case)
        setup_ms = (time.perf_counter_ns() - t0) / 1_000_000
        measured = measure_benchmark(fn, request)
        last_output = measured.pop("lastOutput")
        summary_out = summarize_output(op, last_output)
        validation = {}
        try:
            with open(request["datasetPath"], encoding="utf-8") as fh:
                fresh = json.load(fh)
            val_case = dict(case)
            if op in {"correctors.pld", "correctors.sff"}:
                val_case["options"] = {"random_seed": 42, **case.get("options", {})}
            val_result = prepare_callable(fresh, val_case)()
            validation["validationOutput"] = canonical_output(op, val_result)
        except Exception as err:
            validation["validationError"] = str(err)
        print(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "provider": provider,
                    "caseId": case["id"],
                    "status": "ok",
                    "setupMs": setup_ms,
                    **measured,
                    "output": summary_out,
                    **validation,
                    "warnings": [],
                    "notes": operation_notes(op),
                },
                allow_nan=False,
            )
        )
        return 0
    except Exception as err:
        case_id = request["case"]["id"] if isinstance(request, dict) and isinstance(request.get("case"), dict) else "invalid-request"
        print(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "provider": provider,
                    "caseId": case_id,
                    "status": "error",
                    "error": str(err),
                }
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
