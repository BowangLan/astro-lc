import { expect, test } from "bun:test";
import { measureBenchmark, summarizeBenchmark } from "./benchmark-timing";

test("timing excludes warmups/calibration and retains the eagerly evaluated last output", () => {
  for (const warmup of [0, 2]) {
    let calls = 0;
    const measured = measureBenchmark(() => ({ call: ++calls }), {
      warmup,
      samples: 3,
      minSampleMs: 0.001,
      maxBatchIterations: 1,
    });
    expect(measured.lastOutput.call).toBe(Math.max(1, warmup) + 3);
    expect(measured.samples).toHaveLength(3);
    expect(measured.samples.every((sample) => sample.iterations === 1)).toBe(true);
    expect(measured.summary.medianMs).toBeGreaterThanOrEqual(0);
    expect(measured.warmupMs).toBeGreaterThanOrEqual(0);
    expect(measured.calibrationMs).toBeGreaterThanOrEqual(0);
  }
});

test("p95 is nearest-rank across sample means, not invocation latency", () => {
  const summary = summarizeBenchmark(
    Array.from({ length: 20 }, (_, index) => ({
      msPerIteration: index + 1,
      totalMs: (index + 1) * 2,
      iterations: 2,
    })),
  );
  expect(summary).toEqual({ medianMs: 10.5, p95Ms: 19, minMs: 1, maxMs: 20, meanMs: 10.5 });
});

test("timing rejects invalid counts and durations", () => {
  const options = { warmup: 1, samples: 3, minSampleMs: 25, maxBatchIterations: 1000 };
  for (const changed of [
    { warmup: -1 },
    { samples: 0 },
    { minSampleMs: NaN },
    { maxBatchIterations: 0 },
  ]) {
    expect(() => measureBenchmark(() => 1, { ...options, ...changed })).toThrow();
  }
});
