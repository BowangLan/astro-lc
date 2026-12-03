/** Explicit real-browser integration check; requires build:wasm and installed Chromium. */
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { runBrowserBenchmark } from "./browser-provider";
import type { BenchmarkRequest } from "./benchmark-protocol";

const directory = mkdtempSync(join(tmpdir(), "astro-browser-check-"));
try {
  for (const [label, time, flux, errors] of [
    ["lineage", [0, 1, 1.25, 3.25], [1, 3, 5, 7], [3, 4, 2, 1]],
    ["missing", [0, 1, 1.25, 3.25], [null, 3, 5, 7], [null, 4, null, 1]],
    ["fractional", [-10, -9.95, -9.9, -9.8, -9.7, -9.6], [0, 1, 2, 3, 4, 5], undefined],
  ] as const) {
    const datasetPath = join(directory, `${label}.json`);
    const vector = (values: readonly (number | null)[]) => ({ dtype: "float64", values });
    writeFileSync(
      datasetPath,
      JSON.stringify({
        schemaVersion: 1,
        id: label,
        kind: "lightcurve",
        time: vector(time),
        flux: vector(flux),
        fluxError: errors && vector(errors),
        sourceIndices: { dtype: "uint32", values: time.map((_, i) => 7 + i * 3) },
      }),
    );
    const request: BenchmarkRequest = {
      schemaVersion: 1,
      datasetPath,
      case: {
        id: label,
        datasetId: label,
        operation: "lightcurve.bin",
        options: { period: 100, epoch: 0, binSize: label === "fractional" ? 0.1 : 1 },
      },
      warmup: 2,
      samples: 3,
      minSampleMs: 0.1,
      maxBatchIterations: 20,
    };
    const ts = await runBrowserBenchmark(request, "typescript");
    const wasm = await runBrowserBenchmark(request, "rust-wasm");
    for (const result of [ts, wasm]) {
      assert.equal(result.status, "ok", JSON.stringify(result));
      assert.equal(result.samples?.length, 3);
      assert.equal(result.provider.dedicatedWorker, true);
      assert.equal(result.provider.crossOriginIsolated, true);
      assert.match(result.provider.runtime, /^Chromium .* dedicated worker$/);
      assert.match(String(result.provider.workerBundleSha256), /^[a-f0-9]{64}$/);
    }
    assert.equal(wasm.provider.version, "astro-lightcurve/0.2.0;astro-wasm/0.1.0");
    assert.match(String(wasm.provider.wasmSha256), /^[a-f0-9]{64}$/);
    assert.deepEqual(wasm.validationOutput, ts.validationOutput);
    if (label === "lineage") {
      assert.deepEqual(wasm.validationOutput?.fields.counts, [1, 2, 0, 1]);
      assert.deepEqual(wasm.validationOutput?.fields.memberSourceIndices, [7, 10, 13, 16]);
    }
    const failed = await runBrowserBenchmark(
      { ...request, case: { ...request.case, options: { ...request.case.options, binSize: -1 } } },
      "rust-wasm",
    );
    assert.equal(failed.status, "error");
    assert.equal(failed.samples, undefined);
  }
  console.log(
    "Real Chromium benchmark checks passed: lineage, missingness, fractional boundaries, provenance, and rejection cleanup.",
  );
} finally {
  rmSync(directory, { recursive: true, force: true });
}
