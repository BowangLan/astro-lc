import { expect, spyOn, test } from "bun:test";
import * as numerics from "../src/lib/correctors/pldcorrector/pld-numerics";
import type { FitsObservation } from "../src/features/studio/model/fits";
import {
  extractPldFlux,
  thresholdPldPixels,
} from "../src/lib/correctors/pldcorrector/pldcorrector";
import type { PldOptions } from "../src/lib/correctors/pldcorrector/pld-types";

function pointingTarget() {
  const count = 400;
  const trueFlux = new Float64Array(count);
  const values = new Float64Array(count * 3);
  for (let row = 0; row < count; row++) {
    const position = 0.5 + 0.2 * Math.sin(row * 0.23);
    const stellar = (10000 + 30 * Math.sin(row * 0.006)) * (row >= 180 && row < 190 ? 0.99 : 1);
    trueFlux[row] = stellar;
    values[row * 3] = stellar * position * 1.02;
    values[row * 3 + 1] = stellar * (1 - position) * 0.98;
    values[row * 3 + 2] = 10 + 0.03 * Math.sin(row * 0.11);
  }
  const observation: FitsObservation = {
    target: "Injected transit",
    mission: "K2",
    time: Float64Array.from({ length: count }, (_, i) => i * 0.02),
    timeLabel: "Time (days)",
    series: [],
    quality: null,
    aperture: null,
    pixelFrames: {
      width: 3,
      height: 1,
      unit: "e-/s",
      values,
      errors: new Float64Array(count * 3).fill(0.1),
      cadenceRows: Uint32Array.from({ length: count }, (_, i) => i),
      median: new Float64Array(3),
      min: 0,
      max: 10000,
    },
  };
  const options: PldOptions = {
    pld_order: 3,
    pca_components: 1,
    pld_aperture_mask: [0, 1],
    background_aperture_mask: [2],
    spline_n_knots: 8,
    spline_degree: 3,
    cadence_mask: Array.from({ length: count }, (_, i) => !(i >= 175 && i < 195)),
  };
  return { observation, trueFlux, options };
}

function centeredRms(values: Float64Array) {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
}

test("removes synthetic pointing systematics while preserving a protected transit and stellar trend", () => {
  const { observation, trueFlux, options } = pointingTarget();
  const before = observation.pixelFrames!.values.slice();
  const result = extractPldFlux(observation, [0, 1], options);
  const rawResidual = Float64Array.from(
    trueFlux,
    (truth, i) => before[i * 3] + before[i * 3 + 1] - truth,
  );
  const residual = Float64Array.from(result.flux, (value, i) => value - trueFlux[i]);
  expect(centeredRms(residual)).toBeLessThan(centeredRms(rawResidual) / 30);
  expect(Math.max(...residual) - Math.min(...residual)).toBeLessThan(2);
  expect(result.diagnostics.fitMask.slice(175, 195).every((on) => !on)).toBe(true);
  expect(result.flux.slice(180, 190).every(Number.isFinite)).toBe(true);
  expect(observation.pixelFrames!.values).toEqual(before);
});

test("preserves cadence mapping, missing observations, errors, and quality selection semantics", () => {
  const { observation, options } = pointingTarget();
  const original = extractPldFlux(observation, [0, 1], options);
  const frames = observation.pixelFrames!;
  const reversed = new Float64Array(frames.values.length);
  for (let row = 0; row < 400; row++) {
    for (let pixel = 0; pixel < 3; pixel++)
      reversed[(399 - row) * 3 + pixel] = frames.values[row * 3 + pixel];
  }
  frames.values = reversed;
  frames.cadenceRows = Uint32Array.from({ length: 400 }, (_, i) => 399 - i);
  observation.quality = { name: "QUALITY", flags: new Float64Array(400).fill(32) };
  const reordered = extractPldFlux(observation, [0, 1], options);
  reordered.flux.forEach((value, i) => expect(value).toBeCloseTo(original.flux[i], 8));
  expect(reordered.diagnostics.qualityPolicy).toBe("input-cadences");
  frames.values[frames.cadenceRows[8] * 3] = NaN;
  frames.values[frames.cadenceRows[8] * 3 + 1] = NaN;
  const missing = extractPldFlux(observation, [0, 1], options);
  expect(missing.flux).toHaveLength(400);
  expect(Number.isNaN(missing.flux[8])).toBe(true);
  expect(missing.diagnostics.retainedCadenceIndices).not.toContain(8);
  expect(missing.fluxError[0]).toBeCloseTo(Math.sqrt(0.02), 12);
  frames.values.fill(0, frames.cadenceRows[9] * 3, frames.cadenceRows[9] * 3 + 3);
  const zeroFrame = extractPldFlux(observation, [0, 1], options);
  expect(Number.isNaN(zeroFrame.flux[9])).toBe(true);
  expect(zeroFrame.diagnostics.retainedCadenceIndices).not.toContain(9);
});

test("pipeline masks follow the reference's missing-versus-empty distinction", () => {
  const { observation, options } = pointingTarget();
  const result = extractPldFlux(observation, [0, 1], { ...options, pld_aperture_mask: "pipeline" });
  expect(result.diagnostics.pldPixels).toEqual([0, 1, 2]);
  observation.pixelFrames!.pipelineMask = [false, false, false];
  expect(() =>
    extractPldFlux(observation, [0, 1], { ...options, pld_aperture_mask: "pipeline" }),
  ).toThrow("empty");
});

test("rejects unavailable uncertainties, invalid masks, and invalid reference spline defaults", () => {
  const { observation, options } = pointingTarget();
  expect(() => extractPldFlux(observation, [], options)).toThrow("empty");
  expect(() => extractPldFlux(observation, [3], options)).toThrow(RangeError);
  expect(() => extractPldFlux(observation, [0, 1], { ...options, pca_components: 0 })).toThrow(
    "settings",
  );
  expect(() =>
    extractPldFlux(observation, [0, 1], { ...options, background_aperture_mask: "empty" }),
  ).toThrow("background regressor");
  expect(() => extractPldFlux(observation, [0, 1], { ...options, spline_n_knots: 2 })).toThrow(
    "spline_n_knots",
  );
  observation.pixelFrames!.errors = null;
  expect(() => extractPldFlux(observation, [0, 1], options)).toThrow("FLUX_ERR");
});

test("propagates model uncertainty using reproducible 100-draw samples when requested", () => {
  const { observation, options } = pointingTarget();
  const plain = extractPldFlux(observation, [0, 1], options);
  const first = extractPldFlux(observation, [0, 1], {
    ...options,
    propagate_errors: true,
    random_seed: 123,
  });
  const second = extractPldFlux(observation, [0, 1], {
    ...options,
    propagate_errors: true,
    random_seed: 123,
  });
  expect(first.flux).toEqual(plain.flux);
  expect(first.fluxError).toEqual(second.fluxError);
  expect(first.fluxError.every((value, i) => value >= plain.fluxError[i])).toBe(true);
  expect(first.diagnostics.modelError.some((value) => value > 0)).toBe(true);
});

test("threshold source masks use robust MAD and the nearest four-connected region", () => {
  const image = Float64Array.of(-4, -3, 10, -2, -1, 0, 1, 2, 20);
  expect(thresholdPldPixels(image, 3, 3)).toEqual([8]);
  expect(thresholdPldPixels(image, 3, 3, 0, false)).toEqual([2, 5, 6, 7, 8]);
});

test("rejects oversized spline and polynomial designs before constructing them", () => {
  const spline = spyOn(numerics, "splineColumns");
  const pca = spyOn(numerics, "principalComponents");
  try {
    const { observation, options } = pointingTarget();
    expect(() => extractPldFlux(observation, [0, 1], { ...options, spline_n_knots: 2200 })).toThrow(
      "2,048-column",
    );
    expect(() => extractPldFlux(observation, [0, 1], { ...options, pld_order: 1000000 })).toThrow(
      "2,048-column",
    );
    const count = 110000;
    const longObservation = {
      ...observation,
      time: Float64Array.from({ length: count }, (_, i) => i),
      pixelFrames: {
        ...observation.pixelFrames!,
        cadenceRows: Uint32Array.from({ length: count }, (_, i) => i % observation.time.length),
      },
    };
    // Repeated source rows keep the test input small. The reference defaults would
    // request 2,200 spline columns, each 110,000 entries, if not rejected up front.
    expect(() => extractPldFlux(longObservation, [0, 1])).toThrow("2,048-column");
    expect(spline).not.toHaveBeenCalled();
    expect(pca).not.toHaveBeenCalled();
  } finally {
    spline.mockRestore();
    pca.mockRestore();
  }
});

test("rejects changing missing-pixel support instead of splicing a false transit regressor", () => {
  const { observation } = pointingTarget();
  const frames = observation.pixelFrames!;
  const values = new Float64Array(400 * 5);
  for (let row = 0; row < 400; row++) {
    const transit = row >= 180 && row < 190;
    values.set([transit ? 990 : 1000, transit ? NaN : 10, transit ? 20 : NaN, 100, 200], row * 5);
  }
  observation.mission = "TESS";
  observation.pixelFrames = {
    ...frames,
    width: 5,
    values,
    errors: new Float64Array(values.length).fill(1),
  };
  expect(() => extractPldFlux(observation)).toThrow("same regressor pixels");
});
