import { mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { openFits } from "../../apps/web/src/features/studio/model/fits-file";
import { extractObservation } from "../../apps/web/src/features/studio/model/fits";
import {
  evaluateObservationCapabilities,
  validateLayerConfig,
} from "../../apps/web/src/features/studio/model/layer-constraints";
import type { LayerWorkerResponse } from "../../apps/web/src/features/studio/workers/layer-extraction-protocol";
import { enumerateCases, hash } from "./parity-matrix";
import type { MatrixCase } from "./parity-matrix";
import { compareExact, decodeNumber } from "./exact-comparison";
import type { JsonNumber } from "./exact-comparison";
import {
  lightkurveApplicationSourceHashes as applicationSourceHashes,
  lightkurveHarnessSourceHashes,
} from "./parity-application-sources";

const args = process.argv.slice(2);
const command = args[0];
const option = (name: string, fallback: string) => {
  const index = args.indexOf(name);
  return index === -1 ? fallback : args[index + 1];
};
const cache = resolve(option("--cache", ".cache/lightkurve-parity"));
const suite = option("--suite", "workflows") as "smoke" | "workflows";
const target = option("--target", "worker");
if (!["worker", "algorithm", "frontend-inputs"].includes(target))
  throw new Error("Unknown --target");
const method = option("--method", "all");
if (!["all", "sap", "pld", "sff"].includes(method)) throw new Error("Unknown --method");
const caseId = option("--case", "");
if (!["smoke", "workflows"].includes(suite)) throw new Error("Unknown --suite");
const runDirectory = resolve(cache, suite);
await mkdir(runDirectory, { recursive: true });
const planPath = resolve(runDirectory, "plan.json");
const write = async (path: string, value: unknown) =>
  Bun.write(
    path,
    JSON.stringify(
      value,
      (_, v) =>
        typeof v === "number" && !Number.isFinite(v)
          ? Number.isNaN(v)
            ? "NaN"
            : v > 0
              ? "+Infinity"
              : "-Infinity"
          : v,
      2,
    ) + "\n",
  );

if (command === "plan") {
  const { datasets } = await Bun.file(resolve(cache, "datasets.json")).json();
  const customFile = option("--domains", "");
  const domains = customFile ? await Bun.file(customFile).json() : undefined;
  const cases = [];
  const sources = [];
  for (const dataset of datasets) {
    const file = Bun.file(dataset.path);
    if (Bun.CryptoHasher.hash("sha256", await file.arrayBuffer(), "hex") !== dataset.sha256) {
      throw new Error(`Input hash mismatch: ${dataset.id}`);
    }
    const observation = extractObservation(await openFits(file));
    if (!observation) throw new Error(`No observation parsed: ${dataset.id}`);
    const capabilities = evaluateObservationCapabilities(observation);
    const generated = enumerateCases(dataset.id, observation, suite, domains);
    for (const item of generated)
      cases.push({
        ...item,
        available: capabilities.methods[item.config.method].available,
        unavailableReason: capabilities.methods[item.config.method].reason ?? null,
        validationErrors: validateLayerConfig(item.config, observation),
      });
    sources.push({
      ...dataset,
      pixelStorage: observation.pixelFrames?.values.constructor.name ?? null,
      seriesNames: observation.series.map((s) => s.name),
      centroidSource: observation.centroids?.source ?? null,
      capabilities: Object.fromEntries(
        ["sap", "pld", "sff"].map((m) => [m, capabilities.methods[m as "sap"]]),
      ),
    });
  }
  await write(planPath, {
    schemaVersion: 1,
    suite,
    domains: domains ?? null,
    sources,
    cases,
    matrixSha256: hash({
      inputs: sources.map((source) => ({ id: source.id, sha256: source.sha256 })),
      cases,
    }),
  });
  console.log(`${cases.length} enumerated cases; plan ${planPath}`);
} else if (command === "compare") {
  const applicationHashes = await applicationSourceHashes();
  const harnessHashes = await lightkurveHarnessSourceHashes();
  const plan = await Bun.file(planPath).json();
  const selectedCases = plan.cases.filter(
    (item: MatrixCase) =>
      (method === "all" || item.config.method === method) && (!caseId || item.id === caseId),
  );
  if (!selectedCases.length) throw new Error("No cases match --method/--case filters");
  const referenceIndex = await Bun.file(resolve(runDirectory, "reference-index.json")).json();
  if (referenceIndex.matrixSha256 !== plan.matrixSha256) throw new Error("Stale reference index");
  const artifactDirectory = resolve(
    runDirectory,
    target === "algorithm"
      ? "actual-algorithm"
      : target === "frontend-inputs"
        ? "actual-frontend-inputs"
        : "actual",
  );
  await mkdir(artifactDirectory, { recursive: true });
  const results: Record<string, unknown>[] = [];
  const inputStorage = [];
  for (const source of plan.sources) {
    const file = Bun.file(source.path);
    if (Bun.CryptoHasher.hash("sha256", await file.arrayBuffer(), "hex") !== source.sha256) {
      throw new Error(`Input hash mismatch: ${source.id}`);
    }
    const observation = extractObservation(await openFits(file))!;
    if (target === "algorithm") {
      const native = await Bun.file(
        resolve(cache, "library-inputs", `${source.sha256}-v1.json`),
      ).json();
      if (native.sourceSha256 !== source.sha256) throw new Error("Stale native algorithm input");
      const typed = ({ storage, values }: { storage: string; values: JsonNumber[] }) =>
        storage === "float32"
          ? Float32Array.from(values, decodeNumber)
          : Float64Array.from(values, decodeNumber);
      if (observation.pixelFrames) {
        observation.pixelFrames.values = typed(native.pixelFrames.values);
        observation.pixelFrames.errors = typed(native.pixelFrames.errors);
      }
      for (const series of observation.series) {
        if (!native.series[series.name]) continue;
        // These interfaces describe frontend state; the test adapter deliberately
        // retains the original typed-array constructor across that boundary.
        series.flux = typed(native.series[series.name].flux) as Float64Array;
        series.fluxError = native.series[series.name].fluxError
          ? (typed(native.series[series.name].fluxError) as Float64Array)
          : undefined;
      }
    }
    inputStorage.push({
      dataset: source.id,
      pixelValues: observation.pixelFrames?.values.constructor.name ?? null,
      pixelErrors: observation.pixelFrames?.errors?.constructor.name ?? null,
      series: observation.series.map((series) => ({
        name: series.name,
        flux: series.flux.constructor.name,
        fluxError: series.fluxError?.constructor.name ?? null,
      })),
    });
    const makeWorker = () => {
      const worker = new Worker(
        target !== "worker"
          ? new URL("./algorithm-worker.ts", import.meta.url)
          : new URL(
              "../../apps/web/src/features/studio/workers/layer-extraction.worker.ts",
              import.meta.url,
            ),
      );
      worker.postMessage({
        type: "initialize",
        observation,
        preserveSourceDtype: target === "algorithm",
      });
      return worker;
    };
    let worker = makeWorker();
    try {
      for (const item of selectedCases.filter((c: MatrixCase) => c.dataset === source.id)) {
        const entry = referenceIndex.cases[item.id];
        const base = {
          id: item.id,
          dataset: item.dataset,
          method: item.config.method,
          sourceSha256: source.sha256,
          referenceKey: entry ?? null,
          label: item.label,
          config: item.config,
          validationErrors: item.validationErrors,
        };
        if (!item.available) {
          results.push({ ...base, status: "unsupported-source", reason: item.unavailableReason });
          continue;
        }
        if (!entry) throw new Error(`Missing reference: ${item.id}`);
        const referenceFile = Bun.file(resolve(cache, "references", entry + ".json"));
        const referenceBytes = await referenceFile.arrayBuffer();
        const referenceSha256 = Bun.CryptoHasher.hash("sha256", referenceBytes, "hex");
        const reference = JSON.parse(new TextDecoder().decode(referenceBytes));
        let actual: LayerWorkerResponse;
        try {
          actual = await new Promise<LayerWorkerResponse>((accept, reject) => {
            const timer = setTimeout(
              () => reject(new Error("Layer worker exceeded 30 seconds")),
              30_000,
            );
            worker.onmessage = ({ data }) => {
              clearTimeout(timer);
              accept(data);
            };
            worker.onerror = (event) => {
              clearTimeout(timer);
              reject(new Error(event.message));
            };
            worker.postMessage({
              type: "extract",
              id: results.length + 1,
              key: item.id,
              config: item.config,
            });
          });
        } catch (error) {
          actual = { type: "error", id: results.length + 1, key: item.id, message: String(error) };
          worker.terminate();
          worker = makeWorker();
        }
        const artifactPath = resolve(artifactDirectory, item.id + ".json");
        await write(
          artifactPath,
          actual.type === "result"
            ? {
                ...actual,
                flux: Array.from(actual.flux),
                fluxError: actual.fluxError ? Array.from(actual.fluxError) : null,
              }
            : actual,
        );
        const actualArtifactSha256 = Bun.CryptoHasher.hash(
          "sha256",
          await Bun.file(artifactPath).arrayBuffer(),
          "hex",
        );
        if (reference.error || actual.type === "error") {
          results.push({
            ...base,
            referenceSha256,
            actualArtifactSha256,
            status:
              reference.error && actual.type === "error"
                ? "both-error"
                : reference.error
                  ? "upstream-error"
                  : "app-error",
            upstreamError: reference.error ?? null,
            appError: actual.type === "error" ? actual.message : null,
            upstreamWarnings: reference.warnings,
            appWarnings: actual.type === "result" ? actual.warnings : [],
          });
        } else {
          const flux = compareExact(actual.flux, reference.flux as JsonNumber[]);
          const time = compareExact(observation.time, reference.time as JsonNumber[]);
          results.push({
            ...base,
            referenceSha256,
            actualArtifactSha256,
            status: flux.exact && time.exact ? "exact" : "mismatch",
            flux,
            time,
            apertureExact:
              actual.aperturePixels === undefined
                ? null
                : JSON.stringify(actual.aperturePixels) ===
                  JSON.stringify(reference.aperturePixels),
            upstreamWarnings: reference.warnings,
            appWarnings: actual.warnings ?? [],
          });
        }
        if (results.length % 25 === 0)
          console.log(`${results.length}/${selectedCases.length}: ${item.id}`);
      }
    } finally {
      worker.terminate();
    }
  }
  const counts: Record<string, number> = {};
  for (const result of results)
    counts[String(result.status)] = (counts[String(result.status)] ?? 0) + 1;
  const report = {
    schemaVersion: 1,
    target,
    selection: { method, caseId: caseId || null },
    inputStorage,
    suite,
    matrixSha256: plan.matrixSha256,
    applicationSourceHashes: applicationHashes,
    harnessSourceHashes: harnessHashes,
    referenceEnvironment: referenceIndex.environment,
    runtime: { bun: Bun.version, platform: process.platform, arch: process.arch },
    comparison:
      "Exact numeric array equality; corresponding NaNs equal; signed zeros equal; no tolerance. Native upstream output lengths and times must match.",
    sources: plan.sources.map(
      ({ path: _path, originalRows: _rows, ...source }: Record<string, unknown>) => source,
    ),
    counts,
    results,
  };
  const reportPath = resolve(
    option(
      "--report",
      resolve(
        runDirectory,
        target === "algorithm"
          ? "report-algorithm.json"
          : target === "frontend-inputs"
            ? "report-frontend-inputs.json"
            : "report.json",
      ),
    ),
  );
  if (JSON.stringify(applicationHashes) !== JSON.stringify(await applicationSourceHashes())) {
    throw new Error("Application source changed during the run; rerun comparison.");
  }
  if (JSON.stringify(harnessHashes) !== JSON.stringify(await lightkurveHarnessSourceHashes())) {
    throw new Error("Parity harness changed during the run; rerun comparison.");
  }
  await mkdir(dirname(reportPath), { recursive: true });
  await write(reportPath, report);
  console.log(JSON.stringify({ report: reportPath, counts }, null, 2));
  // Matched failures and unsupported combinations are not successful parity tests.
  process.exitCode = results.some((r) => r.status !== "exact" && r.status !== "unsupported-source")
    ? 1
    : 0;
} else {
  throw new Error(
    "Usage: bun scripts/lightkurve-parity/run.ts plan|compare [--suite smoke|workflows] [--target worker|algorithm|frontend-inputs] [--method all|sap|pld|sff] [--case ID] [--cache DIR] [--domains JSON] [--report FILE]",
  );
}
