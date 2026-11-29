import { createHash } from "node:crypto";
import { dirname, resolve } from "node:path";
import { resolveSapApertureMask } from "../../apps/web/src/lib/photometry/sap/sap-photometry";
import { decodeNumber } from "./exact-comparison";
const manifest = resolve(process.argv[2]);
const directory = dirname(manifest);
const numericRoot = resolve("apps/web/src/lib/correctors/pldcorrector");
const hash = (values: ArrayLike<number>) => {
  const array = Float64Array.from(values, (value) =>
    value === 0 ? 0 : Number.isNaN(value) ? NaN : value,
  );
  return {
    length: array.length,
    sha256: createHash("sha256").update(new Uint8Array(array.buffer)).digest("hex"),
  };
};
// Instrument source clones only: preserve actual raw/PCA-centering code, replace
// backend PCA outputs and stop before regression. These clones stay in cache.
let numerics = await Bun.file(resolve(numericRoot, "pld-numerics.ts")).text();
numerics = numerics
  .replaceAll('"ml-matrix"', JSON.stringify(resolve("apps/web/node_modules/ml-matrix")))
  .replaceAll('"./pld-pca"', JSON.stringify(resolve(numericRoot, "pld-pca")))
  .replaceAll(
    '"../sffcorrector/sff-numerics"',
    JSON.stringify(resolve(numericRoot, "../sffcorrector/sff-numerics")),
  );
const begin = numerics.indexOf(
  "  const decomposition = randomizedPca(matrix, center, count, random);",
);
const end = numerics.indexOf("\nfunction quantile(", begin);
if (begin < 0 || end < 0)
  throw new Error("Unexpected principalComponents source; update audit instrumentation");
numerics =
  numerics.slice(0, begin) +
  `
  const audit=(globalThis as any).__pldAudit;
  audit.pca.push({input:audit.hash(columns.flatMap(column=>[...column])),center:audit.hash(center)});
  const native=audit.nativeStages[audit.pca.length-1];
  if(!native)throw new Error('Missing native PCA stage');
  return native.vectors.map((column:number[])=>Float64Array.from(column));
}
` +
  numerics.slice(end);
const numericClone = resolve(directory, "instrumented-numerics.ts");
await Bun.write(numericClone, numerics);
let corrector = await Bun.file(resolve(numericRoot, "pldcorrector.ts")).text();
corrector = corrector
  .replaceAll('"./pld-types"', JSON.stringify(resolve(numericRoot, "pld-types")))
  .replaceAll('"./pld-pca"', JSON.stringify(resolve(numericRoot, "pld-pca")))
  .replaceAll('"./pld-numerics"', JSON.stringify(numericClone));
const marker = "  if (options.cadence_mask && options.cadence_mask.length !== n)";
if (!corrector.includes(marker))
  throw new Error("Unexpected PLD corrector source; update audit instrumentation");
corrector = corrector.replace(
  marker,
  `  return {audit:{time,flux,errors,indices,aperture,pldPixels,backgroundPixels,spline,priors,columns}} as any;\n` +
    marker,
);
const correctorClone = resolve(directory, "instrumented-corrector.ts");
await Bun.write(correctorClone, corrector);
const { extractPldFlux } = await import(correctorClone);
const files: string[] = await Bun.file(manifest).json(),
  sources = new Map(),
  results = [];
const mask = (preset: string, pixels?: number[]) =>
  preset === "custom" ? (pixels ?? []) : preset === "default" ? "threshold" : preset;
for (const file of files) {
  const fixture = await Bun.file(file).json();
  try {
    if (!sources.has(fixture.inputPath))
      sources.set(fixture.inputPath, await Bun.file(fixture.inputPath).json());
    const source = sources.get(fixture.inputPath),
      config = fixture.config;
    const Value = source.valueStorage === "float32" ? Float32Array : Float64Array;
    const ErrorStorage = source.errorStorage === "float32" ? Float32Array : Float64Array;
    const frames = {
      width: source.width,
      height: source.height,
      values: Value.from(source.values, decodeNumber),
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
      propagate_errors: config.propagateErrors,
      random_seed: config.randomSeed ?? 42,
    };
    const audit = { pca: [], nativeStages: fixture.stages, hash };
    (globalThis as any).__pldAudit = audit;
    const stage = extractPldFlux(
      { mission: source.mission, time: Float64Array.from(source.time), pixelFrames: frames },
      pixels,
      options,
    ).audit;
    const values = {
      time: stage.time,
      rawFlux: stage.flux,
      rawErrors: stage.errors,
      retained: stage.indices,
      aperture: stage.aperture,
      pldPixels: stage.pldPixels,
      backgroundPixels: stage.backgroundPixels,
      spline: stage.spline.flatMap((column) => [...column]),
      priors: stage.priors,
      design: stage.columns.flatMap((column) => [...column]),
    };
    const actual = Object.fromEntries(
      Object.entries(values).map(([key, value]) => [key, hash(value as number[])]),
    );
    const disagreements = Object.keys(actual).filter(
      (key) => JSON.stringify(actual[key]) !== JSON.stringify(fixture.expected[key]),
    );
    const pcaStages = audit.pca.map((entry, index) => ({
      index,
      name: fixture.stages[index].name,
      inputExact: JSON.stringify(entry.input) === JSON.stringify(fixture.stages[index].input),
      centerExact: JSON.stringify(entry.center) === JSON.stringify(fixture.stages[index].center),
      actual: entry,
      expected: { input: fixture.stages[index].input, center: fixture.stages[index].center },
    }));
    results.push({
      id: fixture.id,
      config,
      allPrePcaExact:
        disagreements.length === 0 &&
        pcaStages.every((stage) => stage.inputExact && stage.centerExact),
      disagreements,
      pcaStages,
      actual,
      expected: fixture.expected,
    });
  } catch (error) {
    results.push({
      id: fixture.id,
      config: fixture.config,
      allPrePcaExact: false,
      error: String(error),
    });
  }
}
const counts = {
  cases: results.length,
  allPrePcaExact: results.filter((row) => row.allPrePcaExact).length,
  divergent: results.filter((row) => !row.allPrePcaExact).length,
};
const output = resolve(directory, "summary.json");
await Bun.write(
  output,
  JSON.stringify(
    {
      meaning:
        "Pre-PCA/raw-stage audit; native PCA outputs are injected only after each actual TypeScript PCA input/center is recorded. This does not establish final flux parity.",
      counts,
      results,
    },
    null,
    2,
  ) + "\n",
);
console.log(output, counts);
