"""Shared native-provider timing; all times are milliseconds, no numerical comparisons."""

import math
import statistics
import time


def summarize_benchmark(samples):
    """p95 is nearest-rank across sample means, not individual invocation latency."""
    if not samples:
        raise ValueError("A benchmark requires at least one measured sample.")
    values = sorted(sample["msPerIteration"] for sample in samples)
    return {
        "medianMs": statistics.median(values),
        "p95Ms": values[math.ceil(len(values) * 0.95) - 1],
        "minMs": values[0],
        "maxMs": values[-1],
        "meanMs": statistics.mean(values),
    }


def validate_timing_options(options):
    for field, minimum in [("warmup", 0), ("samples", 1), ("maxBatchIterations", 1)]:
        value = options.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{field} must be an integer >= {minimum}.")
    value = options.get("minSampleMs")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("minSampleMs must be finite and positive.")


def measure_benchmark(callable_, options):
    """Run prepared callable; keep its last output alive until the caller summarizes it."""
    validate_timing_options(options)
    last_output = None
    warmup_ms = 0.0
    calibration_ms = 0.0
    estimate_ms = 0.0
    for _ in range(options["warmup"]):
        started = time.perf_counter_ns()
        last_output = callable_()
        estimate_ms = (time.perf_counter_ns() - started) / 1_000_000
        warmup_ms += estimate_ms
    if options["warmup"] == 0:
        started = time.perf_counter_ns()
        last_output = callable_()
        estimate_ms = (time.perf_counter_ns() - started) / 1_000_000
        calibration_ms = estimate_ms
    iterations = max(1, min(options["maxBatchIterations"], math.ceil(options["minSampleMs"] / max(estimate_ms, 0.001))))
    samples = []
    for _ in range(options["samples"]):
        started = time.perf_counter_ns()
        for _ in range(iterations):
            last_output = callable_()
        total_ms = (time.perf_counter_ns() - started) / 1_000_000
        samples.append({"totalMs": total_ms, "iterations": iterations, "msPerIteration": total_ms / iterations})
    return {
        "warmupMs": warmup_ms,
        "calibrationMs": calibration_ms,
        "samples": samples,
        "summary": summarize_benchmark(samples),
        "lastOutput": last_output,
    }
