import { expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { decodeBenchmarkArray, decodeBenchmarkDataset } from "./benchmark-data";
import { measureBenchmark, summarizeBenchmark } from "./benchmark-timing";
import type { BenchmarkRequest, BenchmarkResponse } from "./benchmark-protocol";
import { canonicalTypeScriptOutput, encodeValidationValues } from "./typescript-validation";

function wireCurve() {
  return {
    schemaVersion: 1,
    id: "codec-test",
    kind: "lightcurve",
    time: { dtype: "float64", values: [0, 1, 2, 3, 4] },
    flux: { dtype: "float32", values: [10, 11, 12, 11, 10] },
    fluxError: { dtype: "float32", values: [1, 1, 1, 1, 1] },
    sourceIndices: { dtype: "uint32", values: [0, 3, 7, 12, 18] },
  };
}

test("benchmark codec preserves float storage and represents JSON null as NaN", () => {
  const decoded = decodeBenchmarkDataset(wireCurve());
  expect(decoded.flux).toBeInstanceOf(Float32Array);
  expect(decoded.time).toBeInstanceOf(Float64Array);
  expect(decoded.sourceIndices).toBeInstanceOf(Uint32Array);
  expect(
    decodeBenchmarkArray({ dtype: "float32", byteOrder: ">", values: [1.25] }, "fitsFlux"),
  ).toEqual(Float32Array.of(1.25));
  expect(() =>
    decodeBenchmarkArray({ dtype: "float32", byteOrder: "invalid", values: [1] }, "fitsFlux"),
  ).toThrow("byteOrder");
  const missing = decodeBenchmarkArray({ dtype: "float64", values: [null, 1] }, "missing");
  expect(Number.isNaN(missing[0])).toBe(true);
  expect(() => decodeBenchmarkArray({ dtype: "uint32", values: [null] }, "indices")).toThrow(
    "null",
  );
  expect(() => decodeBenchmarkArray({ dtype: "uint32", values: [-1] }, "indices")).toThrow(
    "uint32",
  );
  expect(() => decodeBenchmarkArray({ dtype: "int64", values: [1] }, "indices")).toThrow("dtype");
});

test("benchmark codec rejects incompatible columns and pixel row mappings", () => {
  const data = wireCurve();
  expect(() =>
    decodeBenchmarkDataset({ ...data, sourceIndices: { dtype: "uint32", values: [0] } }),
  ).toThrow("length");
  expect(() =>
    decodeBenchmarkDataset({
      ...data,
      pixelFrames: {
        width: 1,
        height: 1,
        values: { dtype: "float32", values: [1, 2, 3, 4, 5] },
        cadenceRows: { dtype: "uint32", values: [0, 1, 2, 3, 9] },
      },
    }),
  ).toThrow("cadenceRows");
});

test("timing excludes warmup/calibration samples, preserves the output sink and bounds batching", () => {
  let calls = 0;
  const measured = measureBenchmark(() => ++calls, {
    warmup: 2,
    samples: 3,
    minSampleMs: 10,
    maxBatchIterations: 4,
  });
  expect(measured.samples).toHaveLength(3);
  expect(measured.samples.every((sample) => sample.iterations >= 1 && sample.iterations <= 4)).toBe(
    true,
  );
  expect(calls).toBe(2 + measured.samples.reduce((sum, sample) => sum + sample.iterations, 0));
  expect(measured.lastOutput).toBe(calls);
  expect(measured.summary.medianMs).toBeGreaterThanOrEqual(0);
  const zeroWarmup = measureBenchmark(() => ++calls, {
    warmup: 0,
    samples: 1,
    minSampleMs: 1,
    maxBatchIterations: 1,
  });
  expect(zeroWarmup.calibrationMs).toBeGreaterThanOrEqual(0);
  expect(zeroWarmup.warmupMs).toBe(0);
  expect(() =>
    measureBenchmark(() => 1, { warmup: -1, samples: 1, minSampleMs: 1, maxBatchIterations: 1 }),
  ).toThrow();
  expect(
    summarizeBenchmark([
      { totalMs: 2, iterations: 2, msPerIteration: 1 },
      { totalMs: 6, iterations: 2, msPerIteration: 3 },
    ]),
  ).toEqual({ medianMs: 2, p95Ms: 3, meanMs: 2, minMs: 1, maxMs: 3 });
});

test("TypeScript provider executes the real API through the external process protocol", () => {
  const directory = mkdtempSync(join(tmpdir(), "astro-benchmark-provider-"));
  try {
    const datasetPath = join(directory, "dataset.json");
    writeFileSync(datasetPath, JSON.stringify(wireCurve()));
    const request: BenchmarkRequest = {
      schemaVersion: 1,
      case: {
        id: "outlier-protocol",
        operation: "lightcurve.outliers",
        datasetId: "codec-test",
        options: {},
      },
      datasetPath,
      warmup: 0,
      samples: 2,
      minSampleMs: 0.01,
      maxBatchIterations: 2,
    };
    const run = spawnSync(
      process.execPath,
      [fileURLToPath(new URL("./typescript-provider.ts", import.meta.url))],
      { input: JSON.stringify(request), encoding: "utf8", timeout: 15000 },
    );
    expect(run.status).toBe(0);
    const response = JSON.parse(run.stdout) as BenchmarkResponse;
    expect(response.status).toBe("ok");
    expect(response.provider.id).toBe("typescript");
    expect(response.samples).toHaveLength(2);
    expect(response.output).toMatchObject({ samples: 5 });
    expect(response.validationOutput).toEqual({
      schemaVersion: 1,
      fields: { mask: [0, 0, 0, 0, 0] },
    });
    expect(response.provider.sourceFingerprint).toMatch(/^[a-f0-9]{64}$/);
    const failed = spawnSync(
      process.execPath,
      [fileURLToPath(new URL("./typescript-provider.ts", import.meta.url))],
      {
        input: JSON.stringify({ ...request, case: { ...request.case, datasetId: "wrong" } }),
        encoding: "utf8",
        timeout: 15000,
      },
    );
    expect(failed.status).not.toBe(0);
    expect((JSON.parse(failed.stdout) as BenchmarkResponse).status).toBe("error");
    const unsupported = spawnSync(
      process.execPath,
      [fileURLToPath(new URL("./typescript-provider.ts", import.meta.url))],
      {
        input: JSON.stringify({
          ...request,
          datasetPath: "missing.json",
          case: { ...request.case, operation: "unavailable.future-method" },
        }),
        encoding: "utf8",
        timeout: 15000,
      },
    );
    expect(unsupported.status).toBe(0);
    expect((JSON.parse(unsupported.stdout) as BenchmarkResponse).status).toBe("unsupported");
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
});

test("validation serialization preserves exact values and orders periodogram columns together", () => {
  expect(
    encodeValidationValues(new Float64Array([1 + Number.EPSILON, NaN, Infinity, -Infinity, -0])),
  ).toEqual([1 + Number.EPSILON, "NaN", "+Infinity", "-Infinity", "-0"]);
  expect(
    canonicalTypeScriptOutput("periodogram.bls", {
      period: new Float64Array([2, 1]),
      power: new Float64Array([20, 10]),
      transitTime: new Float64Array([4, 3]),
      duration: new Float64Array([0.2, 0.1]),
    }).fields,
  ).toEqual({ period: [1, 2], power: [10, 20], transitTime: [3, 4], duration: [0.1, 0.2] });
});
