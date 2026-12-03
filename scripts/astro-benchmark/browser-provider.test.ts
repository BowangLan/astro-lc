import { expect, test } from "bun:test";
import type { BenchmarkRequest } from "./benchmark-protocol";
import { runBrowserBenchmark } from "./browser-provider";

const request: BenchmarkRequest = {
  schemaVersion: 1,
  case: { id: "unsupported", datasetId: "missing", operation: "correctors.pld", options: {} },
  datasetPath: "/does-not-exist",
  warmup: 0,
  samples: 1,
  minSampleMs: 1,
  maxBatchIterations: 1,
};

test("browser providers explicitly reject unsupported operations before IO or browser launch", async () => {
  for (const implementation of ["rust-wasm", "typescript"] as const) {
    const response = await runBrowserBenchmark(request, implementation);
    expect(response.status).toBe("unsupported");
    expect(response.provider.id).toBe(
      implementation === "rust-wasm" ? "browser-wasm" : "browser-typescript",
    );
    expect(response.samples).toBeUndefined();
    expect(response.validationOutput).toBeUndefined();
  }
});

test("browser protocol validates requests before opening browser resources", async () => {
  await expect(
    runBrowserBenchmark(
      { ...request, schemaVersion: 2 } as unknown as BenchmarkRequest,
      "rust-wasm",
    ),
  ).rejects.toThrow("protocol");
});
