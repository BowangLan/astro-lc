import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { correctCbvLightCurve } from "../../apps/web/src/lib/correctors/cbvcorrector/cbvcorrector";
import type { CbvOptions } from "../../apps/web/src/lib/correctors/cbvcorrector/cbv-types";
import { extractPldFlux } from "../../apps/web/src/lib/correctors/pldcorrector/pldcorrector";
import type { PldOptions } from "../../apps/web/src/lib/correctors/pldcorrector/pld-types";
import { correctSffLightCurve } from "../../apps/web/src/lib/correctors/sffcorrector/sffcorrector";
import type { SffOptions } from "../../apps/web/src/lib/correctors/sffcorrector/sff-types";
import { flattenLightCurve } from "../../apps/web/src/lib/lightcurve/flatten/flatten-lightcurve";
import type { FlattenOptions } from "../../apps/web/src/lib/lightcurve/flatten/flatten-lightcurve";
import { foldLightCurve } from "../../apps/web/src/lib/lightcurve/fold/fold-lightcurve";
import { binLightCurve } from "../../apps/web/src/lib/lightcurve/bin/bin-lightcurve";
import { runTransitWorkload } from "./transit-workload";
import type { TransitWorkloadOptions } from "./transit-workload";
import type { FluxInput } from "../../apps/web/src/lib/lightcurve/light-curve-data";
import { outlierMask } from "../../apps/web/src/lib/lightcurve/outliers/remove-outliers";
import { searchPeriods } from "../../apps/web/src/lib/periodogram/period-search/period-search";
import type { PeriodSearchOptions } from "../../apps/web/src/lib/periodogram/period-search/period-search-types";
import { extractPrfLightCurve } from "../../apps/web/src/lib/photometry/prf/prf-photometry";
import type { PrfOptions } from "../../apps/web/src/lib/photometry/prf/prf-types";
import { extractSapLightCurve } from "../../apps/web/src/lib/photometry/sap/sap-photometry";
import type { SapOptions } from "../../apps/web/src/lib/photometry/sap/sap-types";
import { decodeBenchmarkDataset } from "./benchmark-data";
import type { BenchmarkDataset } from "./benchmark-data";
import type {
  BenchmarkCase,
  BenchmarkProvider,
  BenchmarkRequest,
  BenchmarkResponse,
} from "./benchmark-protocol";
import { measureBenchmark } from "./benchmark-timing";
import { canonicalTypeScriptOutput } from "./typescript-validation";

export const typescriptBenchmarkOperations = [
  "workflow.transit",
  "lightcurve.bin",
  "photometry.sap",
  "photometry.prf",
  "correctors.pld",
  "correctors.sff",
  "correctors.cbv",
  "lightcurve.flatten",
  "lightcurve.fold",
  "lightcurve.outliers",
  "periodogram.bls",
  "periodogram.lomb-scargle",
] as const;

function curveInput(data: BenchmarkDataset): FluxInput {
  if (!data.flux) throw new Error("This operation requires dataset.flux.");
  return {
    time: data.time,
    flux: data.flux instanceof Float64Array ? data.flux : Float64Array.from(data.flux),
    fluxError:
      data.fluxError instanceof Float32Array ? Float64Array.from(data.fluxError) : data.fluxError,
    sourceIndices: data.sourceIndices,
    timeMetadata: data.timeMetadata,
    fluxUnit: data.unit,
  };
}

/** Prepare data contracts once; each timed invocation executes the production API directly. */
export function prepareTypeScriptBenchmark(
  benchmarkCase: BenchmarkCase,
  data: BenchmarkDataset,
): () => unknown {
  if (benchmarkCase.datasetId !== data.id)
    throw new Error("Case datasetId does not match dataset.id.");
  const options = benchmarkCase.options;
  switch (benchmarkCase.operation) {
    case "workflow.transit": {
      const input = curveInput(data);
      return () => runTransitWorkload(input, options as unknown as TransitWorkloadOptions);
    }
    case "lightcurve.bin": {
      if (
        typeof options.period !== "number" ||
        typeof options.epoch !== "number" ||
        typeof options.binSize !== "number"
      )
        throw new Error("Binning requires numeric period, epoch, and binSize.");
      const folded = foldLightCurve(curveInput(data), options.period, options.epoch);
      const binSize = options.binSize;
      return () => binLightCurve(folded, binSize);
    }
    case "photometry.sap": {
      const input = { time: data.time, pixelFrames: data.pixelFrames ?? null };
      return () => extractSapLightCurve(input, options as SapOptions);
    }
    case "correctors.pld": {
      const input = {
        time: data.time,
        pixelFrames: data.pixelFrames ?? null,
        mission: data.mission,
      };
      const { aperturePixels, ...correctorOptions } = options;
      if (
        aperturePixels != null &&
        (!Array.isArray(aperturePixels) || aperturePixels.some((value) => !Number.isInteger(value)))
      ) {
        throw new Error("options.aperturePixels must be an array of integer pixel indices.");
      }
      return () =>
        extractPldFlux(
          input,
          aperturePixels as number[] | undefined,
          correctorOptions as PldOptions,
        );
    }
    case "correctors.sff": {
      if (!data.flux || !data.centroidCol || !data.centroidRow)
        throw new Error("SFF requires flux and both centroid columns.");
      const input = {
        time: data.time,
        flux: data.flux,
        fluxError: data.fluxError,
        centroidCol: data.centroidCol,
        centroidRow: data.centroidRow,
        mission: data.mission,
        unit: data.unit,
      };
      return () => correctSffLightCurve(input, options as SffOptions);
    }
    case "correctors.cbv": {
      const curve = curveInput(data);
      if (!data.cbvs?.length) throw new Error("CBV correction requires real calibration vectors.");
      const input = {
        ...curve,
        mission: data.mission,
        unit: data.unit,
        cadenceno: data.cadenceno,
        cbvs: data.cbvs,
      };
      return () => correctCbvLightCurve(input, options as CbvOptions);
    }
    case "photometry.prf": {
      const input = {
        time: data.time,
        pixelFrames: data.pixelFrames ?? null,
        mission: data.mission,
        channel: data.channel,
        targetId: data.targetId,
        posCorr1: data.posCorr1,
        posCorr2: data.posCorr2,
        calibration: data.calibration ?? null,
      };
      return () => extractPrfLightCurve(input, options as PrfOptions);
    }
    case "lightcurve.flatten": {
      const input = curveInput(data);
      return () => flattenLightCurve(input, options as FlattenOptions);
    }
    case "lightcurve.fold": {
      const input = curveInput(data);
      if (
        typeof options.period !== "number" ||
        (options.epoch !== undefined && typeof options.epoch !== "number")
      )
        throw new Error("Folding requires a numeric period and optional epoch.");
      const period = options.period;
      const epoch = options.epoch as number | undefined;
      return () => foldLightCurve(input, period, epoch);
    }
    case "lightcurve.outliers": {
      const input = curveInput(data);
      return () => outlierMask(input.flux);
    }
    case "periodogram.bls":
    case "periodogram.lomb-scargle": {
      const input = curveInput(data);
      const settings = {
        ...options,
        method: benchmarkCase.operation === "periodogram.bls" ? "bls" : "lomb-scargle",
      } as PeriodSearchOptions;
      return () => searchPeriods(input, settings);
    }
    default:
      throw new Error(`Unsupported TypeScript operation: ${benchmarkCase.operation}.`);
  }
}

/** A small workload receipt, not a numerical comparison or a correctness assertion. */
export function summarizeTypeScriptOutput(
  operation: string,
  output: unknown,
): Record<string, number> {
  if (operation === "lightcurve.outliers" && output instanceof Uint8Array) {
    const rejected = output.reduce((sum, value) => sum + value, 0);
    return { samples: output.length, rejected, retained: output.length - rejected };
  }
  if (!output || typeof output !== "object") throw new Error("Algorithm returned no data.");
  const result = output as {
    binned?: { flux: Float64Array };
    flux?: Float64Array;
    curve?: FluxInput;
    period?: Float64Array;
    power?: Float64Array;
  };
  const flux = result.flux ?? result.curve?.flux ?? result.binned?.flux;
  if (!flux) throw new Error("Algorithm returned no flux column.");
  let finiteFlux = 0;
  let fluxSum = 0;
  for (const value of flux) {
    if (Number.isFinite(value)) {
      finiteFlux++;
      fluxSum += value;
    }
  }
  if (!finiteFlux)
    throw new Error("Algorithm returned no finite flux samples; no successful timing is reported.");
  const summary: Record<string, number> = { samples: flux.length, finiteFlux, fluxSum };
  if (result.power) {
    summary.trialCount = result.power.length;
    if (!result.power.length || !result.power.some(Number.isFinite))
      throw new Error("Period search returned no finite trials.");
  }
  return summary;
}

function sourceFingerprint() {
  const root = fileURLToPath(new URL("../../", import.meta.url));
  const library = join(root, "apps/web/src/lib");
  const files: string[] = [];
  function visit(directory: string) {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) visit(path);
      else if (entry.name.endsWith(".ts")) files.push(path);
    }
  }
  visit(library);
  const hash = createHash("sha256");
  for (const path of files.sort())
    hash.update(relative(root, path)).update("\0").update(readFileSync(path)).update("\0");
  return hash.digest("hex");
}

function providerMetadata(): BenchmarkProvider {
  let revision = "unknown";
  try {
    revision = execFileSync("git", ["rev-parse", "HEAD"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
  } catch {
    /* Source archive without Git metadata. */
  }
  const fingerprint = sourceFingerprint();
  const adapterHash = createHash("sha256");
  for (const filename of [
    "typescript-provider.ts",
    "benchmark-data.ts",
    "benchmark-timing.ts",
    "benchmark-protocol.ts",
    "typescript-validation.ts",
    "transit-workload.ts",
  ]) {
    adapterHash
      .update(filename)
      .update("\0")
      .update(readFileSync(new URL(filename, import.meta.url)))
      .update("\0");
  }
  const dependencyLockSha256 = createHash("sha256")
    .update(readFileSync(new URL("../../bun.lock", import.meta.url)))
    .digest("hex");
  return {
    id: "typescript",
    version: fingerprint,
    runtime: `Bun ${process.versions.bun ?? "unknown"}`,
    gitRevision: revision,
    sourceFingerprint: fingerprint,
    adapterFingerprint: adapterHash.digest("hex"),
    dependencyLockSha256,
    timingBoundary:
      "production numerical API; excludes engine snapshots, workers, parsing, IO and process startup",
  };
}

export function runTypeScriptBenchmark(
  request: BenchmarkRequest,
  provider = providerMetadata(),
): BenchmarkResponse {
  if (
    request.schemaVersion !== 1 ||
    !request.case?.id ||
    !request.case.operation ||
    typeof request.datasetPath !== "string" ||
    !request.case.options ||
    typeof request.case.options !== "object"
  )
    throw new Error("Invalid benchmark protocol request.");
  if (!typescriptBenchmarkOperations.some((operation) => operation === request.case.operation)) {
    return {
      schemaVersion: 1,
      provider,
      caseId: request.case.id,
      status: "unsupported",
      reason: `No TypeScript benchmark for ${request.case.operation}.`,
    };
  }
  const started = performance.now();
  const dataset = decodeBenchmarkDataset(JSON.parse(readFileSync(request.datasetPath, "utf8")));
  const callable = prepareTypeScriptBenchmark(request.case, dataset);
  const setupMs = performance.now() - started;
  const { lastOutput, ...timing } = measureBenchmark(callable, request);
  const output = summarizeTypeScriptOutput(request.case.operation, lastOutput);
  let validation: Pick<BenchmarkResponse, "validationOutput" | "validationError">;
  try {
    // Fresh inputs isolate this run from mutations and measured invocation counts.
    const freshData = decodeBenchmarkDataset(JSON.parse(readFileSync(request.datasetPath, "utf8")));
    const validationCase = ["correctors.pld", "correctors.sff"].includes(request.case.operation)
      ? { ...request.case, options: { random_seed: 42, ...request.case.options } }
      : request.case;
    const validationResult = prepareTypeScriptBenchmark(validationCase, freshData)();
    validation = {
      validationOutput: canonicalTypeScriptOutput(request.case.operation, validationResult),
    };
  } catch (error) {
    validation = { validationError: error instanceof Error ? error.message : String(error) };
  }
  const warnings =
    (lastOutput as { diagnostics?: { warnings?: readonly string[] }; warnings?: readonly string[] })
      .diagnostics?.warnings ??
    (lastOutput as { warnings?: readonly string[] }).warnings ??
    [];
  return {
    schemaVersion: 1,
    provider,
    caseId: request.case.id,
    status: "ok",
    setupMs,
    ...timing,
    output,
    ...validation,
    warnings,
    notes: [
      "Native Bun timing is not a browser or WASM performance measurement.",
      "Input construction is excluded; fresh corrector setup inside each production API is included.",
    ],
  };
}

if ((import.meta as ImportMeta & { main?: boolean }).main) {
  let request: BenchmarkRequest | undefined;
  try {
    request = JSON.parse(readFileSync(0, "utf8")) as BenchmarkRequest;
    process.stdout.write(`${JSON.stringify(runTypeScriptBenchmark(request))}\n`);
  } catch (error) {
    process.stdout.write(
      `${JSON.stringify({ schemaVersion: 1, provider: { id: "typescript", version: "1", runtime: `Bun ${process.versions.bun ?? "unknown"}` }, caseId: request?.case?.id ?? "invalid-request", status: "error", error: error instanceof Error ? error.message : String(error) } satisfies BenchmarkResponse)}\n`,
    );
    process.exitCode = 1;
  }
}
