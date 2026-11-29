import { createHash } from "node:crypto";
import {
  computeWindowPoints,
  createSplineColumns,
  createSparseSplineColumns,
  estimateArclength,
  mean,
  median,
  percentile,
  populationStd,
} from "../../apps/web/src/lib/correctors/sffcorrector/sff-numerics";
import { decodeNumber } from "./exact-comparison";
const path = process.argv[2];
const cases = await Bun.file(path).json();
const inputCache = new Map();
const hash = (values: ArrayLike<number>) => {
  const numbers = Float64Array.from(values, (value) =>
    value === 0 ? 0 : Number.isNaN(value) ? NaN : value,
  );
  return {
    length: numbers.length,
    sha256: createHash("sha256").update(new Uint8Array(numbers.buffer)).digest("hex"),
  };
};
const results = [];
for (const item of cases) {
  try {
    if (!inputCache.has(item.inputPath))
      inputCache.set(item.inputPath, await Bun.file(item.inputPath).json());
    const input = inputCache.get(item.inputPath),
      options = item.options;
    const Flux = input.fluxStorage === "float32" ? Float32Array : Float64Array;
    const ErrorStorage = input.errorStorage === "float32" ? Float32Array : Float64Array;
    const rawFlux = Flux.from(input.flux, decodeNumber),
      rawError = ErrorStorage.from(input.fluxError, decodeNumber);
    const rawTime = Float64Array.from(input.time, decodeNumber),
      rawCol = Float64Array.from(input.centroidCol, decodeNumber),
      rawRow = Float64Array.from(input.centroidRow, decodeNumber);
    const keep = Array.from({ length: rawFlux.length }, (_, i) => i).filter(
      (i) =>
        Number.isFinite(rawTime[i]) &&
        Number.isFinite(rawFlux[i]) &&
        Number.isFinite(rawError[i]) &&
        Number.isFinite(rawCol[i]) &&
        Number.isFinite(rawRow[i]),
    );
    const time = Float64Array.from(keep, (i) => rawTime[i]),
      col = Float64Array.from(keep, (i) => rawCol[i]),
      row = Float64Array.from(keep, (i) => rawRow[i]);
    const flux = new Flux(keep.length),
      errors = new ErrorStorage(keep.length);
    const sample = new Flux(keep.length);
    for (let i = 0; i < keep.length; i++) sample[i] = rawFlux[keep[i]];
    const normalizationIndices = Array.from({ length: rawFlux.length }, (_, i) => i).filter(
      (i) =>
        Number.isFinite(rawTime[i]) && Number.isFinite(rawFlux[i]) && Number.isFinite(rawError[i]),
    );
    const normalizationSample = new Flux(normalizationIndices.length);
    for (let i = 0; i < normalizationIndices.length; i++)
      normalizationSample[i] = rawFlux[normalizationIndices[i]];
    const divisor = input.unit ? median(normalizationSample) : 1;
    for (let i = 0; i < keep.length; i++) {
      flux[i] = sample[i] / divisor;
      errors[i] = rawError[keep[i]] / divisor;
    }
    const arc = estimateArclength(col, row),
      points = computeWindowPoints(col, row, options.windows, arc, options.breakindex);
    const build = options.sparse ? createSparseSplineColumns : createSplineColumns;
    const terms = Math.floor((time[time.length - 1] - time[0]) / options.timescale);
    const columns = build(time, { nKnots: terms, degree: 3 }),
      priorMu = [],
      priorSigma = columns.map(() => 1000 * populationStd(flux) + 1e-6);
    let start = 0;
    for (let i = 0; i < terms; i++) {
      const size = Math.floor(flux.length / terms) + (i < flux.length % terms ? 1 : 0);
      priorMu.push(mean(flux.subarray(start, start + size)));
      start += size;
    }
    const lower = [0, ...points],
      upper = [...points, arc.length];
    for (let w = 0; w < lower.length; w++) {
      const local = arc.subarray(lower[w], upper[w]),
        set = new Set(local);
      const knots = Array.from({ length: options.bins - 1 }, (_, i) =>
        percentile(local, (i + 1) * (100 / options.bins)),
      );
      const masked = Float64Array.from(arc, (v) => (set.has(v) ? v : 0)),
        extra = build(masked, { knots, degree: options.degree });
      columns.push(...extra);
      for (const _column of extra) {
        priorMu.push(0);
        priorSigma.push(10000 * populationStd(flux.subarray(lower[w], upper[w])) + 1e-6);
      }
    }
    const values = {
      time,
      normalizedFlux: flux,
      normalizedErrors: errors,
      arclength: arc,
      windowPoints: points,
      designMatrix: columns.flatMap((c) => [...c]),
      priorMu,
      priorSigma,
    };
    const actual = Object.fromEntries(
      Object.entries(values).map(([key, value]) => [key, hash(value)]),
    );
    const disagreements = Object.keys(actual).filter(
      (key) => JSON.stringify(actual[key]) !== JSON.stringify(item.expected[key]),
    );
    results.push({
      id: item.id,
      config: item.config,
      allPreFitExact: disagreements.length === 0,
      disagreements,
      actual,
      expected: item.expected,
    });
  } catch (error) {
    results.push({ id: item.id, config: item.config, allPreFitExact: false, error: String(error) });
  }
}
const counts = {
  cases: results.length,
  allPreFitExact: results.filter((r) => r.allPreFitExact).length,
  divergent: results.filter((r) => !r.allPreFitExact).length,
};
const output = path.replace(/manifest\.json$/, "summary.json");
await Bun.write(output, JSON.stringify({ counts, results }, null, 2) + "\n");
console.log(output, counts);
