import type {
  BenchmarkSample,
  BenchmarkSummary,
  BenchmarkTimingOptions,
} from "./benchmark-protocol";

/** Nearest-rank p95 of per-sample means, not a per-invocation latency percentile. */
export function summarizeBenchmark(samples: readonly BenchmarkSample[]): BenchmarkSummary {
  if (!samples.length) throw new Error("A benchmark requires at least one measured sample.");
  const values = samples.map((sample) => sample.msPerIteration).sort((a, b) => a - b);
  const middle = Math.floor(values.length / 2);
  return {
    medianMs: values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2,
    p95Ms: values[Math.ceil(values.length * 0.95) - 1],
    minMs: values[0],
    maxMs: values.at(-1)!,
    meanMs: values.reduce((sum, value) => sum + value, 0) / values.length,
  };
}

function validateOptions(options: BenchmarkTimingOptions) {
  if (!Number.isInteger(options.warmup) || options.warmup < 0)
    throw new Error("warmup must be a nonnegative integer.");
  if (!Number.isInteger(options.samples) || options.samples < 1)
    throw new Error("samples must be a positive integer.");
  if (!Number.isFinite(options.minSampleMs) || options.minSampleMs <= 0)
    throw new Error("minSampleMs must be finite and positive.");
  if (!Number.isInteger(options.maxBatchIterations) || options.maxBatchIterations < 1)
    throw new Error("maxBatchIterations must be a positive integer.");
}

/**
 * Time only the already-prepared callable. No forced GC or output serialization
 * runs inside the timer. The last result remains live for a post-timing summary.
 * The callable is synchronous, including Rust/Go WASM exports. A warmup (or one calibration call
 * with warmup=0) chooses a bounded batch size for every measured sample.
 */
export function measureBenchmark<Value>(callable: () => Value, options: BenchmarkTimingOptions) {
  validateOptions(options);
  let lastOutput: Value | undefined;
  let warmupMs = 0;
  let calibrationMs = 0;
  let estimateMs = 0;
  for (let index = 0; index < options.warmup; index++) {
    const started = performance.now();
    lastOutput = callable();
    estimateMs = performance.now() - started;
    warmupMs += estimateMs;
  }
  if (options.warmup === 0) {
    const started = performance.now();
    lastOutput = callable();
    estimateMs = performance.now() - started;
    calibrationMs = estimateMs;
  }
  const iterations = Math.max(
    1,
    Math.min(
      options.maxBatchIterations,
      Math.ceil(options.minSampleMs / Math.max(estimateMs, 0.001)),
    ),
  );
  const samples: BenchmarkSample[] = [];
  for (let sample = 0; sample < options.samples; sample++) {
    const started = performance.now();
    for (let iteration = 0; iteration < iterations; iteration++) {
      lastOutput = callable();
    }
    const totalMs = performance.now() - started;
    samples.push({ totalMs, iterations, msPerIteration: totalMs / iterations });
  }
  return {
    warmupMs,
    calibrationMs,
    samples,
    summary: summarizeBenchmark(samples),
    lastOutput: lastOutput as Value,
  };
}
