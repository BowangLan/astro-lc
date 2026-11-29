import { expect, test } from "bun:test";
import { correctSffLightCurve } from "../src/lib/correctors/sffcorrector/sffcorrector";
import {
  computeWindowPoints,
  estimateArclength,
  findThrusterFirings,
  fitGaussian1dLM,
  gradient1d,
  populationStd,
} from "../src/lib/correctors/sffcorrector/sff-numerics";
import type { SffInput, SffOptions } from "../src/lib/correctors/sffcorrector/sff-types";

function mulberry32(seed: number) {
  let state = seed | 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRandom(rng: () => number) {
  return (
    Math.sqrt(-2 * Math.log(Math.max(Number.MIN_VALUE, rng()))) * Math.cos(2 * Math.PI * rng())
  );
}

/**
 * Generates a synthetic K2-like light curve with periodic thruster firings
 * (sawtooth roll drift), nonlinear roll-dependent flux systematics, slow
 * stellar variability, and a box transit.
 */
function syntheticK2Target(seed = 42) {
  const rng = mulberry32(seed);
  const count = 800;
  // Realistic K2 cadence: ~20 days with thruster resets every ~0.5 days (20 cadences),
  // so every SFF window spans multiple roll cycles and separates roll motion from time trends.
  const rollPeriod = 20;
  const baselineFlux = 10000;

  const time = new Float64Array(count);
  const centroidCol = new Float64Array(count);
  const centroidRow = new Float64Array(count);
  const stellarSignal = new Float64Array(count);
  const transitSignal = new Float64Array(count);
  const rollSystematics = new Float64Array(count);
  const trueFlux = new Float64Array(count);
  const flux = new Float64Array(count);
  const fluxError = new Float64Array(count);

  for (let i = 0; i < count; i++) {
    const t = (i / (count - 1)) * 20;
    time[i] = t;

    // Sawtooth K2 roll drift with sharp thruster resets every `rollPeriod` cadences
    const phase = (i % rollPeriod) / rollPeriod;
    const drift = 0.05 * Math.sin((2 * Math.PI * i) / count);
    const arcPos = phase + drift;
    centroidCol[i] = 100 + 0.85 * arcPos + 0.003 * gaussianRandom(rng);
    centroidRow[i] = 200 + 0.55 * arcPos + 0.003 * gaussianRandom(rng);

    // Slow stellar oscillation (~7-day period) + box transit centered at t = 10 d
    const stellar = 1 + 0.004 * Math.sin((2 * Math.PI * t) / 7);
    const transit = t >= 9.75 && t <= 10.25 ? -0.006 : 0;
    // Strong intra-pixel flat-fielding systematics (~1.5% peak-to-peak) driven by centroid position
    const centeredPos = arcPos - 0.5;
    const roll = 0.014 * centeredPos + 0.008 * centeredPos * centeredPos;

    stellarSignal[i] = baselineFlux * stellar;
    transitSignal[i] = baselineFlux * transit;
    rollSystematics[i] = baselineFlux * roll;
    trueFlux[i] = baselineFlux * (stellar + transit);
    flux[i] = baselineFlux * (stellar + transit + roll + 0.0002 * gaussianRandom(rng));
    fluxError[i] = 2.0;
  }

  const input: SffInput = {
    time,
    flux,
    fluxError,
    centroidCol,
    centroidRow,
    unit: "e-/s",
    mission: "K2",
  };

  const transitMask = Array.from(
    { length: count },
    (_, i) => !(time[i] >= 9.65 && time[i] <= 10.35),
  );
  return { input, trueFlux, stellarSignal, transitSignal, rollSystematics, transitMask };
}

function centeredRms(values: ArrayLike<number>): number {
  const finite: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (Number.isFinite(values[i])) finite.push(values[i]);
  }
  const avg = finite.reduce((sum, v) => sum + v, 0) / finite.length;
  return Math.sqrt(finite.reduce((sum, v) => sum + (v - avg) ** 2, 0) / finite.length);
}

test("removes synthetic K2 roll systematics while preserving stellar variability and transit", () => {
  const { input, trueFlux, transitMask } = syntheticK2Target();
  const fluxBefore = input.flux.slice();
  const colBefore = input.centroidCol.slice();
  const rowBefore = input.centroidRow.slice();

  const result = correctSffLightCurve(input, {
    windows: 8,
    bins: 5,
    timescale: 2.0,
    restore_trend: true,
    cadence_mask: transitMask,
  });

  const rawResidual = Float64Array.from(input.flux, (v, i) => v - trueFlux[i]);
  const correctedResidual = Float64Array.from(result.flux, (v, i) => v - trueFlux[i]);

  expect(centeredRms(correctedResidual)).toBeLessThan(centeredRms(rawResidual) / 5);

  // Transit depth (~60 e-/s) should be preserved in the corrected curve.
  const inTransit: number[] = [];
  const outTransit: number[] = [];
  for (let i = 0; i < input.time.length; i++) {
    const t = input.time[i];
    if (t >= 9.8 && t <= 10.2) inTransit.push(result.flux[i]);
    else if ((t >= 9.0 && t <= 9.5) || (t >= 10.5 && t <= 11.0)) outTransit.push(result.flux[i]);
  }
  const inMean = inTransit.reduce((a, b) => a + b, 0) / inTransit.length;
  const outMean = outTransit.reduce((a, b) => a + b, 0) / outTransit.length;
  const recoveredDepth = outMean - inMean;
  expect(recoveredDepth).toBeGreaterThan(48);
  expect(recoveredDepth).toBeLessThan(72);

  // Transit cadences were excluded from fit mask yet still received finite corrected flux.
  expect(result.diagnostics.fitMask.some((on, i) => !transitMask[i] && on)).toBe(false);
  expect(result.flux.every(Number.isFinite)).toBe(true);
  expect(result.diagnostics.method).toBe("sff");
  expect(result.diagnostics.windowPoints.length).toBeGreaterThan(0);

  // Inputs must not be mutated.
  expect(input.flux).toEqual(fluxBefore);
  expect(input.centroidCol).toEqual(colBefore);
  expect(input.centroidRow).toEqual(rowBefore);
});

test("restore_trend true preserves long-term stellar trend while false removes it", () => {
  const { input, trueFlux, transitMask } = syntheticK2Target();

  const flattened = correctSffLightCurve(input, {
    windows: 8,
    bins: 5,
    timescale: 2.0,
    restore_trend: false,
    cadence_mask: transitMask,
  });
  const restored = correctSffLightCurve(input, {
    windows: 8,
    bins: 5,
    timescale: 2.0,
    restore_trend: true,
    cadence_mask: transitMask,
  });

  // Out-of-transit scatter should drop dramatically when the stellar trend is removed.
  const outFlattened = Array.from(flattened.flux).filter((_, i) => transitMask[i]);
  const outRestored = Array.from(restored.flux).filter((_, i) => transitMask[i]);
  expect(populationStd(outFlattened)).toBeLessThan(populationStd(outRestored) / 5);
  expect(populationStd(outFlattened)).toBeLessThan(4);

  // Restored curve should closely follow the true stellar+transit curve.
  const restoredResidual = Float64Array.from(restored.flux, (v, i) => v - trueFlux[i]);
  expect(centeredRms(restoredResidual)).toBeLessThan(8);
});

test("supports windows, bins, timescale, breakindex (int & array), degree, sparse, sigma, niters", () => {
  const { input, trueFlux, transitMask } = syntheticK2Target();
  const base: SffOptions = {
    windows: 6,
    bins: 6,
    timescale: 2.5,
    degree: 2,
    restore_trend: true,
    cadence_mask: transitMask,
    sigma: 4,
    niters: 3,
  };

  const dense = correctSffLightCurve(input, { ...base, sparse: false });
  const sparse = correctSffLightCurve(input, { ...base, sparse: true });
  expect(dense.diagnostics.windows).toBe(6);
  expect(dense.diagnostics.bins).toBe(6);
  expect(dense.diagnostics.timescale).toBe(2.5);
  expect(dense.diagnostics.degree).toBe(2);
  expect(dense.diagnostics.iterations).toBe(3);

  const rawRms = centeredRms(Float64Array.from(input.flux, (v, i) => v - trueFlux[i]));
  expect(centeredRms(Float64Array.from(dense.flux, (v, i) => v - trueFlux[i]))).toBeLessThan(
    rawRms / 5,
  );
  expect(centeredRms(Float64Array.from(sparse.flux, (v, i) => v - trueFlux[i]))).toBeLessThan(
    rawRms / 5,
  );

  // Single integer breakindex and windows=1
  const singleBreak = correctSffLightCurve(input, {
    windows: 1,
    breakindex: 400,
    timescale: 3.0,
    restore_trend: true,
  });
  expect(singleBreak.diagnostics.windowPoints).toEqual([400]);

  // Array of breakindices with multiple windows
  const multiBreak = correctSffLightCurve(input, {
    windows: 4,
    breakindex: [200, 600],
    timescale: 3.0,
  });
  expect(multiBreak.diagnostics.windowPoints).toContain(200);
  expect(multiBreak.diagnostics.windowPoints).toContain(600);

  // Lightkurve keeps its time spline cubic; it rejects insufficient degrees
  // of freedom instead of silently changing the requested correction model.
  expect(() =>
    correctSffLightCurve(input, {
      windows: 4,
      timescale: 15,
      restore_trend: false,
    }),
  ).toThrow("at least 4");

  // Additional design matrix (full-length)
  const extraColumn = Array.from({ length: input.time.length }, (_, i) => [
    Math.sin((2 * Math.PI * i) / 80),
  ]);
  const withExtra = correctSffLightCurve(input, {
    windows: 6,
    timescale: 2.0,
    additional_design_matrix: extraColumn,
  });
  expect(withExtra.flux.every(Number.isFinite)).toBe(true);
});

test("propagates regression uncertainty reproducibly when propagate_errors is true", () => {
  const { input, transitMask } = syntheticK2Target();
  const opts: SffOptions = {
    windows: 6,
    bins: 5,
    timescale: 2.5,
    cadence_mask: transitMask,
  };

  const plain = correctSffLightCurve(input, opts);
  const first = correctSffLightCurve(input, {
    ...opts,
    propagate_errors: true,
    random_seed: 2026,
  });
  const second = correctSffLightCurve(input, {
    ...opts,
    propagate_errors: true,
    random_seed: 2026,
  });

  expect(first.flux).toEqual(plain.flux);
  expect(first.fluxError).toEqual(second.fluxError);
  expect(first.fluxError.every((value, i) => value >= plain.fluxError[i])).toBe(true);
  expect(first.fluxError.some((value, i) => value > plain.fluxError[i])).toBe(true);
});

test("emits Lightkurve warning when mission is TESS", () => {
  const { input } = syntheticK2Target();
  const tessInput: SffInput = { ...input, mission: "TESS" };
  const result = correctSffLightCurve(tessInput, { windows: 5, timescale: 3.0 });
  expect(
    result.diagnostics.warnings.some((w) => w.includes("not suitable for use with TESS")),
  ).toBe(true);
});

test("rejects zero centroid motion, explicit NaN centroids, and non-positive flux errors", () => {
  const { input } = syntheticK2Target();

  // Zero centroid motion
  const staticInput: SffInput = {
    ...input,
    centroidCol: new Float64Array(input.time.length).fill(100),
    centroidRow: new Float64Array(input.time.length).fill(200),
  };
  expect(() => correctSffLightCurve(staticInput)).toThrow("no centroid motion");

  // Explicitly passed centroid_col option containing NaN
  const badCol = input.centroidCol.slice();
  badCol[10] = NaN;
  expect(() => correctSffLightCurve(input, { centroid_col: badCol })).toThrow(
    "Centroids contain NaN values.",
  );

  // All-NaN centroids on input
  const allNanInput: SffInput = {
    ...input,
    centroidCol: new Float64Array(input.time.length).fill(NaN),
    centroidRow: new Float64Array(input.time.length).fill(NaN),
  };
  expect(() => correctSffLightCurve(allNanInput)).toThrow("Centroids contain NaN values.");

  // Non-positive fluxError
  const badErr = input.fluxError!.slice();
  badErr[5] = 0;
  expect(() => correctSffLightCurve({ ...input, fluxError: badErr })).toThrow(
    "smaller than or equal to zero",
  );
});

test("preserves full input length and maps NaNs at excluded cadences for flux, fluxError, and centroids", () => {
  const { input } = syntheticK2Target();
  const n = input.time.length;

  const flux = input.flux.slice();
  const fluxError = input.fluxError!.slice();
  const centroidCol = input.centroidCol.slice();
  const centroidRow = input.centroidRow.slice();
  const time = input.time.slice();

  time[3] = NaN;
  flux[12] = NaN;
  fluxError[25] = NaN;
  centroidCol[40] = NaN;
  centroidRow[55] = NaN;

  const excluded = [3, 12, 25, 40, 55];
  const result = correctSffLightCurve(
    { ...input, time, flux, fluxError, centroidCol, centroidRow },
    { windows: 6, timescale: 2.5 },
  );

  expect(result.flux).toHaveLength(n);
  expect(result.fluxError).toHaveLength(n);
  expect(result.diagnostics.arclength).toHaveLength(n);
  expect(result.diagnostics.model).toHaveLength(n);
  expect(result.diagnostics.splineModel).toHaveLength(n);
  expect(result.diagnostics.sffModel).toHaveLength(n);
  expect(result.diagnostics.fitMask).toHaveLength(n);
  expect(result.diagnostics.retainedCadenceIndices).toHaveLength(n - excluded.length);

  for (const idx of excluded) {
    expect(Number.isNaN(result.flux[idx])).toBe(true);
    expect(Number.isNaN(result.fluxError[idx])).toBe(true);
    expect(Number.isNaN(result.diagnostics.arclength[idx])).toBe(true);
    expect(Number.isNaN(result.diagnostics.model[idx])).toBe(true);
    expect(result.diagnostics.fitMask[idx]).toBe(false);
    expect(result.diagnostics.retainedCadenceIndices).not.toContain(idx);
  }

  // Remaining cadences are finite.
  for (const idx of result.diagnostics.retainedCadenceIndices) {
    expect(Number.isFinite(result.flux[idx])).toBe(true);
    expect(Number.isFinite(result.fluxError[idx])).toBe(true);
  }

  // Missing / all-NaN fluxError falls back to unweighted regression cleanly.
  const unweighted = correctSffLightCurve(
    { ...input, fluxError: null },
    { windows: 6, timescale: 2.5 },
  );
  expect(unweighted.flux.every(Number.isFinite)).toBe(true);
});

test("numerical helpers match numpy/lightkurve definitions", () => {
  // gradient1d: 1st-order edges, 2nd-order interior
  const g = gradient1d(Float64Array.of(1, 2, 4, 7, 11));
  expect(Array.from(g)).toEqual([1, 1.5, 2.5, 3.5, 4]);

  // estimateArclength flips anticorrelated col
  const colPos = Float64Array.of(10, 11, 12, 13);
  const colNeg = Float64Array.of(13, 12, 11, 10);
  const row = Float64Array.of(20, 21, 22, 23);
  const arcPos = estimateArclength(colPos, row);
  const arcNeg = estimateArclength(colNeg, row);
  arcPos.forEach((v, i) => expect(arcNeg[i]).toBeCloseTo(v, 12));

  // fitGaussian1dLM recovers Gaussian parameters accurately
  const xs = Float64Array.from({ length: 201 }, (_, i) => -0.1 + i * 0.001);
  const ys = Float64Array.from(xs, (x) => 42 * Math.exp(-0.5 * ((x - 0.003) / 0.015) ** 2));
  const ws = Float64Array.from(ys, (y) => Math.sqrt(y));
  const fit = fitGaussian1dLM(xs, ys, ws);
  expect(fit.amplitude).toBeCloseTo(42, 4);
  expect(fit.mean).toBeCloseTo(0.003, 5);
  expect(fit.stddev).toBeCloseTo(0.015, 5);

  // findThrusterFirings + computeWindowPoints locate periodic thruster resets
  const { input } = syntheticK2Target();
  const arc = estimateArclength(input.centroidCol, input.centroidRow);
  const thrusters = findThrusterFirings(arc);
  const thrusterIdx = thrusters.flatMap((on, i) => (on ? [i] : []));
  expect(thrusterIdx.length).toBeGreaterThanOrEqual(10);
  const wps = computeWindowPoints(input.centroidCol, input.centroidRow, 8, arc, null);
  expect(wps.length).toBeGreaterThanOrEqual(5);
  expect(wps.every((wp) => wp > 0 && wp < input.time.length)).toBe(true);
});
