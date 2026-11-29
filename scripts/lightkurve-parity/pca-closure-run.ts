/** All-case PLD causal controls. Clones/overrides live only in the ignored cache.
 * Production extraction and the exact Lightkurve oracle are never substituted.
 */
import { createHash } from "node:crypto";
import { dirname, resolve } from "node:path";
import { resolveSapApertureMask } from "../../apps/web/src/lib/photometry/sap/sap-photometry";
import { decodeNumber } from "./exact-comparison";
import { lightkurveApplicationSourceHashes } from "./parity-application-sources";

const manifest = resolve(process.argv[2]);
const directory = dirname(manifest);
const root = resolve("apps/web/src/lib/correctors/pldcorrector");
const sha256 = async (path: string) =>
  createHash("sha256")
    .update(new Uint8Array(await Bun.file(path).arrayBuffer()))
    .digest("hex");
const applicationSourceHashes = await lightkurveApplicationSourceHashes();
const matrixPackagePath = "apps/web/node_modules/ml-matrix/package.json";
const matrixEntrypointPath = "apps/web/node_modules/ml-matrix/matrix.mjs";
const portableDependencies = {
  "ml-matrix": {
    version: (await Bun.file(matrixPackagePath).json()).version,
    packagePath: matrixPackagePath,
    packageSha256: await sha256(matrixPackagePath),
    entrypointPath: matrixEntrypointPath,
    entrypointSha256: await sha256(matrixEntrypointPath),
  },
};
const numericHash = (columns: readonly Float64Array[]) => {
  const flat = Float64Array.from(
    columns.flatMap((column) => [...column]),
    (v) => (v === 0 ? 0 : v),
  );
  return createHash("sha256").update(new Uint8Array(flat.buffer)).digest("hex");
};
let numeric = await Bun.file(resolve(root, "pld-numerics.ts")).text();
numeric = numeric
  .replace(/"\.\.\/\.\.\/numerics\/([^"]+)"/g, (_match, path) =>
    JSON.stringify(resolve(root, "../../numerics", path)),
  )
  .replaceAll('"ml-matrix"', JSON.stringify(resolve("apps/web/node_modules/ml-matrix")))
  .replaceAll('"./pld-pca"', JSON.stringify(resolve(root, "pld-pca")))
  .replaceAll(
    '"../sffcorrector/sff-numerics"',
    JSON.stringify(resolve(root, "../sffcorrector/sff-numerics")),
  );
const pcaMarker = "  const decomposition = randomizedPca(matrix, center, count, random);";
if (!numeric.includes(pcaMarker)) throw new Error("PCA source instrumentation marker changed");
numeric = numeric.replace(
  pcaMarker,
  `
  const control = (globalThis as any).__pcaClosure;
  if (control.nativeStages) {
    const stage = control.nativeStages[control.nativeIndex++];
    if (!stage) throw new Error('Missing native PCA control stage');
    return stage.vectors.map((column: number[]) => Float64Array.from(column));
  }
` + pcaMarker,
);
const numericPath = resolve(directory, "closure-numerics.ts");
await Bun.write(numericPath, numeric);
let corrector = await Bun.file(resolve(root, "pldcorrector.ts")).text();
corrector = corrector
  .replaceAll('"./pld-types"', JSON.stringify(resolve(root, "pld-types")))
  .replaceAll('"./pld-pca"', JSON.stringify(resolve(root, "pld-pca")))
  .replaceAll('"./pld-numerics"', JSON.stringify(numericPath));
const designMarker = "  if (options.cadence_mask && options.cadence_mask.length !== n)";
const fitMarker = "    coefficients = fit.coefficients;";
if (!corrector.includes(designMarker) || !corrector.includes(fitMarker))
  throw new Error("PLD source marker changed");
corrector = corrector
  .replace(
    designMarker,
    "  (globalThis as any).__pcaClosure.designHash = (globalThis as any).__pcaClosure.hash(columns);\n" +
      designMarker,
  )
  .replace(
    fitMarker,
    fitMarker +
      "\n    (globalThis as any).__pcaClosure.coefficients.push(coefficients.slice());" +
      "\n    (globalThis as any).__pcaClosure.normalSystems.push({ precision: fit.precision.to2DArray(), target: fit.target.to1DArray(), mask: fitMask });",
  );
const correctorPath = resolve(directory, "closure-corrector.ts");
await Bun.write(correctorPath, corrector);
const { extractPldFlux } = await import(correctorPath);
const files: string[] = await Bun.file(manifest).json();
const sources = new Map();
const paths = [];
for (const file of files) {
  const fixture = await Bun.file(file).json();
  if (!sources.has(fixture.inputPath))
    sources.set(fixture.inputPath, await Bun.file(fixture.inputPath).json());
  const source = sources.get(fixture.inputPath),
    config = fixture.config;
  const Storage = source.valueStorage === "float32" ? Float32Array : Float64Array;
  const ErrorStorage = source.errorStorage === "float32" ? Float32Array : Float64Array;
  const frames = {
    width: source.width,
    height: source.height,
    values: Storage.from(source.values, decodeNumber),
    errors: ErrorStorage.from(source.errors, decodeNumber),
    pipelineMask: source.pipelineMask,
    cadenceRows: Uint32Array.from(source.time, (_, i) => i),
  };
  const pixels =
    config.apertureMask === "threshold"
      ? undefined
      : resolveSapApertureMask(
          frames,
          config.apertureMask === "custom" ? config.customPixels : config.apertureMask,
        ).aperturePixels;
  const mask = (preset: string, selection?: number[]) =>
    preset === "custom" ? (selection ?? []) : preset === "default" ? "threshold" : preset;
  const options = {
    pld_order: config.pldOrder,
    pca_components: config.pcaComponents,
    pld_aperture_mask:
      config.pldApertureMask === "auto"
        ? undefined
        : mask(config.pldApertureMask, config.pldCustomPixels),
    background_aperture_mask: mask(config.backgroundApertureMask, config.backgroundCustomPixels),
    spline_n_knots: config.splineNKnots,
    spline_degree: config.splineDegree,
    normalize_background_pixels: config.normalizeBackgroundPixels,
    restore_trend: config.restoreTrend,
    sparse: config.sparse,
    sigma: config.sigma,
    niters: config.niters,
    cadence_mask:
      config.cadenceMask === "unflagged" ? source.quality.map((v: number) => v === 0) : undefined,
    propagate_errors: false,
    random_seed: config.randomSeed ?? 42,
  };
  const runs = [];
  for (const native of [false, true]) {
    const stages: { name: string; vectors: number[][] }[] = [];
    const control = {
      nativeStages: native ? fixture.stages : null,
      nativeIndex: 0,
      hash: numericHash,
      coefficients: [] as number[][],
      normalSystems: [] as unknown[],
      designHash: "",
    };
    (globalThis as any).__pcaClosure = control;
    const result = extractPldFlux(
      { mission: source.mission, time: Float64Array.from(source.time), pixelFrames: frames },
      pixels,
      {
        ...options,
        pca_trace(name, vectors) {
          stages.push({ name, vectors: vectors.map((column) => [...column]) });
        },
      },
    );
    runs.push({
      mode: native ? "native-pca" : "actual",
      flux: [...result.flux],
      model: [...result.diagnostics.model],
      splineModel: [...result.diagnostics.splineModel],
      fitMask: result.diagnostics.fitMask,
      stages,
      coefficients: control.coefficients,
      normalSystems: control.normalSystems,
      designHash: control.designHash,
    });
  }
  const output = resolve(directory, fixture.id + ".actual.json");
  await Bun.write(
    output,
    JSON.stringify({
      id: fixture.id,
      config,
      metadata: {
        schemaVersion: 2,
        applicationSourceHashes,
        portableDependencies,
        inputSha256: await sha256(fixture.inputPath),
        fixtureSha256: await sha256(file),
        runnerSha256: await sha256(import.meta.path),
      },
      runs,
    }) + "\n",
  );
  paths.push(output);
  if (paths.length % 25 === 0) console.log(`PLD closure ${paths.length}/${files.length}`);
}
await Bun.write(resolve(directory, "actual-manifest.json"), JSON.stringify(paths) + "\n");
await Bun.write(
  resolve(directory, "source-index.json"),
  JSON.stringify({
    schemaVersion: 2,
    applicationSourceHashes,
    portableDependencies,
    runnerSha256: await sha256(import.meta.path),
    manifestSha256: await sha256(manifest),
  }) + "\n",
);
