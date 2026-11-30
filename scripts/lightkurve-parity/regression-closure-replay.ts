/** Source-bound exact SFF closure, with native coefficients injected only at the
 * diagnosed linear-solve boundary in a temporary copy of the real corrector.
 * The production source is unchanged; every upstream/downstream operation runs.
 */
import { createHash } from "node:crypto";
import { gunzipSync } from "node:zlib";
import { resolve } from "node:path";
import {
  multiplyColumns,
  median,
} from "../../apps/web/src/lib/correctors/sffcorrector/sff-numerics";
import { compareExact, decodeNumber } from "./exact-comparison";

const root = resolve(import.meta.dir, "../..");
const cache = resolve(root, ".cache/lightkurve-parity");
const hash = (data: Uint8Array | string) => createHash("sha256").update(data).digest("hex");
const digest = async (path: string) => hash(new Uint8Array(await Bun.file(path).arrayBuffer()));
const numericHash = (values: ArrayLike<number | boolean>) => {
  const array = Float64Array.from(values, (value) => (Number(value) === 0 ? 0 : Number(value)));
  return { length: array.length, sha256: hash(new Uint8Array(array.buffer)) };
};
async function applicationHashes() {
  const paths = [
    "apps/web/src/features/studio/model/fits-file.ts",
    "apps/web/src/features/studio/model/fits.ts",
    "apps/web/src/features/studio/workers/layer-extraction.worker.ts",
    "apps/web/src/features/studio/model/light-curve-layer.ts",
    "apps/web/src/features/studio/model/layer-constraints.ts",
  ];
  for (const directory of [
    "photometry/sap",
    "correctors/pldcorrector",
    "correctors/sffcorrector",
    "numerics/ieee754",
    "numerics/blas",
    "numerics/lapack",
  ])
    for await (const path of new Bun.Glob(`apps/web/src/lib/${directory}/*.ts`).scan({ cwd: root }))
      paths.push(path);
  return Object.fromEntries(
    await Promise.all(paths.sort().map(async (path) => [path, await digest(resolve(root, path))])),
  );
}
const sourceHashes = await applicationHashes();
const matrixPackagePath = "apps/web/node_modules/ml-matrix/package.json";
const matrixEntrypointPath = "apps/web/node_modules/ml-matrix/matrix.mjs";
const portableDependencies = {
  "ml-matrix": {
    version: (await Bun.file(resolve(root, matrixPackagePath)).json()).version,
    packagePath: matrixPackagePath,
    packageSha256: await digest(resolve(root, matrixPackagePath)),
    entrypointPath: matrixEntrypointPath,
    entrypointSha256: await digest(resolve(root, matrixEntrypointPath)),
  },
};
const plan = await Bun.file(resolve(cache, "workflows/plan.json")).json();
const referenceIndex = await Bun.file(resolve(cache, "workflows/reference-index.json")).json();
const manifestPath = resolve(cache, "sff-prestage-audit/manifest.json");
const manifest = await Bun.file(manifestPath).json();
const controlsPath = resolve(cache, "regression-closure-native-kernels.json");
const controls = await Bun.file(controlsPath).json();
if (controls.traceSchemaVersion !== 3)
  throw new Error("Regenerate native kernel controls from trace v3 first");
const byId = new Map(controls.results.map((item: any) => [item.id, item]));
const originalPath = resolve(root, "apps/web/src/lib/correctors/sffcorrector/sffcorrector.ts");
const original = await Bun.file(originalPath).text();
const marker = "      sparse,\n    );\n    const iterModel";
if (original.split(marker).length !== 2) throw new Error("SFF replay injection point changed");
const instrumented = original
  .replace(
    marker,
    "      sparse,\n    );\n    (globalThis as any).__sffClosureReplay(fit, allColumns, workingFlux, workingErr, tmpMask, priorMu, priorSigma, iter);\n    const iterModel",
  )
  .replace(
    'from "./sff-types"',
    `from ${JSON.stringify(resolve(root, "apps/web/src/lib/correctors/sffcorrector/sff-types"))}`,
  )
  .replace(
    'from "./sff-numerics"',
    `from ${JSON.stringify(resolve(root, "apps/web/src/lib/correctors/sffcorrector/sff-numerics"))}`,
  );
const replayPath = resolve(cache, "regression-closure-source-replay.ts");
await Bun.write(replayPath, instrumented);
const { correctSffLightCurve } = await import(replayPath);
const results = [];
for (const item of manifest) {
  const path = resolve(cache, `regression-closure-native/${item.id}.json.gz`);
  const compressed = new Uint8Array(await Bun.file(path).arrayBuffer());
  const x = JSON.parse(gunzipSync(compressed).toString());
  if (x.schemaVersion !== 3 || x.matrixSha256 !== plan.matrixSha256)
    throw new Error(`Stale trace ${item.id}`);
  if ((await digest(item.inputPath)) !== x.inputSha256) throw new Error(`Stale input ${item.id}`);
  const control: any = byId.get(item.id);
  if (control.nativeTraceSha256 !== hash(compressed)) throw new Error(`Stale controls ${item.id}`);
  const input = await Bun.file(item.inputPath).json();
  const planned = plan.cases.find((entry: any) => entry.id === item.id);
  const source = plan.sources.find((entry: any) => entry.id === planned.dataset);
  const referenceKey = referenceIndex.cases[item.id];
  if ((await digest(resolve(cache, `references/${referenceKey}.json`))) !== x.referenceSha256)
    throw new Error(`Stale reference ${item.id}`);
  const Flux = input.fluxStorage === "float32" ? Float32Array : Float64Array;
  const Errors = input.errorStorage === "float32" ? Float32Array : Float64Array;
  const boundaries: any[] = [];
  (globalThis as any).__sffClosureReplay = (
    fit: any,
    columns: Float64Array[],
    flux: any,
    errors: any,
    mask: boolean[],
    mu: number[],
    sigma: number[],
    iteration: number,
  ) => {
    const expected =
      iteration === 0 ? x.firstFit : iteration === x.iterations.length - 1 ? x : null;
    boundaries.push({
      iteration,
      maskExact: JSON.stringify(numericHash(mask)) === JSON.stringify(x.iterations[iteration].mask),
      normal: expected ? compareExact(fit.precision.to1DArray(), expected.normal.flat()) : null,
      target: expected ? compareExact(fit.target.to1DArray(), expected.target) : null,
      coefficients: compareExact(fit.coefficients, x.iterations[iteration].coefficientValues),
      design:
        iteration === 0
          ? compareExact(
              columns.flatMap((c) => Array.from(c)),
              x.columns.flat(),
            )
          : null,
      flux: iteration === 0 ? compareExact(flux, x.flux) : null,
      errors: iteration === 0 ? compareExact(errors, x.errors) : null,
      priorMu: iteration === 0 ? compareExact(mu, x.priorMu) : null,
      priorSigma: iteration === 0 ? compareExact(sigma, x.priorSigma) : null,
    });
    fit.coefficients = x.iterations[iteration].coefficientValues;
  };
  const result = correctSffLightCurve(
    {
      time: Float64Array.from(input.time, decodeNumber),
      flux: Flux.from(input.flux, decodeNumber),
      fluxError: Errors.from(input.fluxError, decodeNumber),
      centroidCol: Float64Array.from(input.centroidCol, decodeNumber),
      centroidRow: Float64Array.from(input.centroidRow, decodeNumber),
      unit: input.unit,
      mission: input.mission,
    },
    item.options,
  );
  const retained = input.time.flatMap((value: any, i: number) =>
    Number.isFinite(decodeNumber(value)) &&
    [input.flux[i], input.fluxError[i], input.centroidCol[i], input.centroidRow[i]].every(
      (v: any) => Number.isFinite(decodeNumber(v)),
    )
      ? [i]
      : [],
  );
  const columns = x.columns.map((column: number[]) => Float64Array.from(column));
  const models = x.components.map((component: any) => ({
    name: component.name,
    format: component.format,
    columnMajor: component.columnMajor,
    comparison: compareExact(
      multiplyColumns(
        columns.slice(component.columnStart, component.columnStart + component.columnCount),
        x.coefficients.slice(component.columnStart, component.columnStart + component.columnCount),
        x.flux.length,
        x.config.sparse,
        component.columnMajor,
      ),
      component.model,
    ),
  }));
  const fullModel = multiplyColumns(columns, x.coefficients, x.flux.length, x.config.sparse);
  const spline = x.components.find((component: any) => component.name === "spline");
  const trend = multiplyColumns(
    columns.slice(spline.columnStart, spline.columnStart + spline.columnCount),
    x.coefficients.slice(spline.columnStart, spline.columnStart + spline.columnCount),
    x.flux.length,
    x.config.sparse,
    spline.columnMajor,
  );
  const center = median(fullModel),
    trendCenter = median(trend);
  const reconstructed = Float64Array.from(
    x.flux,
    (value: number, i: number) =>
      (value - (fullModel[i] - center) + (x.config.restoreTrend ? trend[i] - trendCenter : 0)) *
      x.rawMean,
  );
  const replayFlux = compareExact(
    Float64Array.from(retained, (i: number) => result.flux[i]),
    x.nativeFlux,
  );
  const finalFlux = compareExact(reconstructed, x.nativeFlux);
  const finalMask = compareExact(
    Float64Array.from(retained, (i: number) => Number(result.diagnostics.fitMask[i])),
    x.finalFitMask.map(Number),
  );
  const exactBoundaries = boundaries.every(
    (b) => b.maskExact && (!b.normal || b.normal.exact) && (!b.target || b.target.exact),
  );
  const exactUpstream = ["design", "flux", "errors", "priorMu", "priorSigma"].every(
    (k) => boundaries[0][k].exact,
  );
  const modelExact =
    models.every((m: any) => m.comparison.exact) &&
    compareExact(fullModel, x.nativeUncenteredModel).exact;
  const coefficientsExact = boundaries.every((b) => b.coefficients.exact);
  const frontendGrid = input.time.length !== x.flux.length;
  const numericsClosed =
    exactUpstream &&
    exactBoundaries &&
    modelExact &&
    finalFlux.exact &&
    replayFlux.exact &&
    finalMask.exact;
  results.push({
    id: item.id,
    config: x.config,
    inputSha256: x.inputSha256,
    prestageInputSha256: x.inputSha256,
    prestageInputPath: item.inputPath,
    sourceSha256: source.sha256,
    sourceId: source.id,
    referenceKey,
    referenceSha256: x.referenceSha256,
    nativeTraceSha256: hash(compressed),
    nativeTraceSchemaVersion: x.schemaVersion,
    nativeArrayOracleExact: x.nativeArrayOracleExact,
    originalCadenceCount: input.time.length,
    nativeCadenceCount: x.flux.length,
    frontendCadenceGridSkip: frontendGrid,
    earliestDivergence: !numericsClosed
      ? "unclosed-boundary"
      : coefficientsExact
        ? frontendGrid
          ? "frontend-cadence-grid"
          : "none"
        : "linear-solve",
    firstFit: boundaries[0],
    lastFit: boundaries.at(-1),
    iterationMasksExact: boundaries.every((b) => b.maskExact),
    iterationCoefficientsExact: coefficientsExact,
    iterationCoefficients: boundaries.map((b) => ({
      iteration: b.iteration,
      comparison: b.coefficients,
    })),
    modelWithNativeCoefficients: {
      full: compareExact(fullModel, x.nativeUncenteredModel),
      components: models,
      finalFlux,
    },
    nativeCoefficientReplay: {
      flux: replayFlux,
      fitMask: finalMask,
      iterations: boundaries.length,
      coefficientSubstitutionRequired: !coefficientsExact,
    },
    solverControls: control.controls,
    firstFitSolverControls: control.firstFitControls,
  });
  if (results.length % 25 === 0) console.log("SFF closure replay", results.length);
}
delete (globalThis as any).__sffClosureReplay;
if (JSON.stringify(sourceHashes) !== JSON.stringify(await applicationHashes()))
  throw new Error("Application sources changed during replay");
for (const dependency of Object.values(portableDependencies)) {
  if (
    (await digest(resolve(root, dependency.packagePath))) !== dependency.packageSha256 ||
    (await digest(resolve(root, dependency.entrypointPath))) !== dependency.entrypointSha256
  )
    throw new Error("Portable numerical dependency changed during replay");
}
const counts = {
  cases: results.length,
  closedAtLinearSolve: results.filter((r) => r.earliestDivergence === "linear-solve").length,
  exactProductionNumerics: results.filter(
    (r) => r.iterationCoefficientsExact && r.earliestDivergence !== "unclosed-boundary",
  ).length,
  noDivergence: results.filter((r) => r.earliestDivergence === "none").length,
  exactNativeCoefficientReplay: results.filter((r) => r.nativeCoefficientReplay.flux.exact).length,
  frontendCadenceGridSkips: results.filter((r) => r.frontendCadenceGridSkip).length,
};
await Bun.write(
  resolve(root, "docs/lightkurve-regression-closure.json"),
  JSON.stringify(
    {
      schemaVersion: 1,
      traceSchemaVersion: 3,
      matrixSha256: plan.matrixSha256,
      applicationSourceHashes: sourceHashes,
      portableDependencies,
      metadata: { portableDependencies },
      inputManifestSha256: await digest(manifestPath),
      nativeKernelReportSha256: await digest(controlsPath),
      validatorSha256: await digest(import.meta.path),
      originalCorrectorSha256: await digest(originalPath),
      instrumentation:
        "Only coefficient values replaced after each real fit; native masks and first/last normal and target verified. All upstream and downstream production operations execute.",
      comparison:
        "Exact numeric arrays; matching NaNs and numerical signed zeros equal; no tolerance.",
      counts,
      results,
    },
    null,
    2,
  ) + "\n",
);
console.log(counts);
