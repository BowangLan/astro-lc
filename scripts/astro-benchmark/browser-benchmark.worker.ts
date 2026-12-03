/** Bundled for a real Chromium module worker; no Node/Bun numerical execution. */
import type * as WasmBindings from "../../packages/astro-wasm/generated/astro_wasm";
import { createRustWasmAstroImplementation } from "../../apps/web/src/lib/astro/implementations/rust-wasm/rust-wasm-implementation";
import { binLightCurve } from "../../apps/web/src/lib/lightcurve/bin/bin-lightcurve";
import type { BinnedLightCurve } from "../../apps/web/src/lib/lightcurve/bin/bin-lightcurve";
import { foldLightCurve } from "../../apps/web/src/lib/lightcurve/fold/fold-lightcurve";
import { decodeBenchmarkDataset } from "./benchmark-data";
import type { BenchmarkProvider, BenchmarkRequest, BenchmarkResponse } from "./benchmark-protocol";
import { measureBenchmark } from "./benchmark-timing";
import { canonicalTypeScriptOutput } from "./typescript-validation";

export interface BrowserBenchmarkPayload {
  request: BenchmarkRequest;
  dataset: unknown;
  implementation: "rust-wasm" | "typescript";
  provider: BenchmarkProvider;
}

async function run(payload: BrowserBenchmarkPayload): Promise<BenchmarkResponse> {
  const { request, implementation } = payload;
  const started = performance.now();
  const options = request.case.options;
  if (request.case.operation !== "lightcurve.bin")
    throw new Error("Unsupported browser operation.");
  if (
    ![options.period, options.epoch, options.binSize].every(
      (v) => typeof v === "number" && Number.isFinite(v),
    )
  )
    throw new Error("Binning requires finite numeric period, epoch, and binSize.");
  const period = options.period as number,
    epoch = options.epoch as number,
    binSize = options.binSize as number;
  let bin = binLightCurve;
  let version = payload.provider.version;
  if (implementation === "rust-wasm") {
    const bindingsUrl = "/astro_wasm.js";
    const bindings = (await import(bindingsUrl)) as typeof WasmBindings;
    await bindings.default({ module_or_path: "/astro_wasm_bg.wasm" });
    // Invoke the actual synchronous Studio adapter, including all copies and free().
    const adapter = createRustWasmAstroImplementation(async () => bindings);
    await adapter.initialize?.();
    const handler = adapter.operations["lightcurve.bin"]!;
    bin = (input, size) => handler({ input, binSize: size }, {}) as BinnedLightCurve;
    version = bindings.implementation_version();
  }
  const prepare = () => {
    const data = decodeBenchmarkDataset(payload.dataset);
    if (data.id !== request.case.datasetId)
      throw new Error("Case datasetId does not match dataset.id.");
    if (!data.flux) throw new Error("Binning requires dataset.flux.");
    const folded = foldLightCurve(
      {
        time: data.time,
        flux: Float64Array.from(data.flux),
        fluxError: data.fluxError ? Float64Array.from(data.fluxError) : undefined,
        sourceIndices: data.sourceIndices,
        timeMetadata: data.timeMetadata,
      },
      period,
      epoch,
    );
    return () => bin(folded, binSize);
  };
  const callable = prepare();
  const setupMs = performance.now() - started;
  const { lastOutput, ...timing } = measureBenchmark(callable, request);
  // Separate fresh inputs/execution; serialization never runs inside the timer.
  const validationOutput = canonicalTypeScriptOutput(request.case.operation, prepare()());
  return {
    schemaVersion: 1,
    provider: {
      ...payload.provider,
      version,
      dedicatedWorker: true,
      crossOriginIsolated: globalThis.crossOriginIsolated,
    },
    caseId: request.case.id,
    status: "ok",
    setupMs,
    ...timing,
    output: {
      bins: lastOutput.time.length,
      retainedCadences: lastOutput.memberSourceIndices.length,
    },
    validationOutput,
    notes: [
      "Real Chromium dedicated worker; no native Bun or Node numerical execution.",
      "Folding/decoding, browser startup, WASM compilation, worker messages and serialization are excluded from numerical timings.",
      "WASM input copies, output typed-array copies and result.free() are included via the production Studio adapter.",
      "Fold setup uses exported float64 phases, as Studio does; it does not retain native Astropy TimeDelta low parts.",
    ],
  };
}

const worker = globalThis as unknown as {
  onmessage: (event: MessageEvent<BrowserBenchmarkPayload>) => void;
  postMessage: (response: BenchmarkResponse) => void;
};
worker.onmessage = ({ data }) => {
  void run(data)
    .then((response) => worker.postMessage(response))
    .catch((error) =>
      worker.postMessage({
        schemaVersion: 1,
        provider: data.provider,
        caseId: data.request.case.id,
        status: "error",
        error: error instanceof Error ? error.message : String(error),
      }),
    );
};
